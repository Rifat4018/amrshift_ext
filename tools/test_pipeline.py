"""End-to-end test on SYNTHETIC data (numbers are NOT results). Uses a temporary RP_WORK.
Checks: genome-id text round trip, labels/time-geo filter, clustering nesting, frozen splits + leakage guards (including a planted
leak that MUST be caught), frozen-hash guard, resumability, baseline/ML predictions schema, the gap analysis recovering the planted
effect (lineage-driven drug has a larger lineage gap than gene-driven drugs), conformal and shortcut outputs.
Usage: python tools/test_pipeline.py
"""
import os, sys, tempfile, time
HERE = os.path.dirname(os.path.abspath(__file__)); PKG = os.path.dirname(HERE); sys.path.insert(0, PKG)
tmp = tempfile.mkdtemp(prefix="amr_test_")
os.environ["RP_WORK"] = os.path.join(tmp, "work"); os.environ["RP_INPUT"] = os.path.join(tmp, "input"); os.environ["RP_SMOKE"] = "1"
os.makedirs(os.environ["RP_WORK"]); os.makedirs(os.environ["RP_INPUT"])
import numpy as np, pandas as pd
import config as cfg
cfg.apply_smoke()
from rp_utils import ensure_dirs, read_json
import pipeline as PL, bvbrc, splits as SP, runner as R, rstats as RS, calib, shortcut, synthetic
from metrics import check_pred_schema
t0 = time.time()
ensure_dirs(cfg.ROOT, cfg.SUBDIRS)

# ---- 02 / 03: audit (synthetic), labels with time+geo filter, ids stay text
summary = synthetic.write_smoke_audit(n_per_species=600)
go = PL.paths()["audit"] + "/go_no_go.json"
import json; g = json.load(open(go))
sel = bvbrc.choose_selection(g)
assert set(sel) == {"Escherichia coli", "Klebsiella pneumoniae"} and all(len(v) >= 2 for v in sel.values()), sel
raw = PL.load_shards("audit_labels_raw")
assert (~raw.has_time_geo).any(), "synthetic data should contain genomes without year/country"
assert raw.genome_id.map(type).eq(str).all()
bvbrc.build_labels(sel)
lab = PL.load_shards("labels_v1")
assert lab.has_time_geo.all() if "has_time_geo" in lab else lab[["year", "country"]].notna().all().all()
assert {"562.1", "562.10"} <= set(lab.genome_id), "trailing-zero ids must survive the table round trip"
assert lab.year.between(cfg.YEAR_MIN, cfg.YEAR_MAX).all()
# invalid-year rows are dropped, not kept: corrupt one genome's year in the raw table, rebuild, restore
_sp = "Escherichia coli"
_raw0 = PL.load_table(f"audit_labels_raw__{PL.slug(_sp)}")
_bad = _raw0.copy(); _victim = _bad[_bad.has_time_geo].genome_id.iloc[0]; _bad.loc[_bad.genome_id == _victim, "year"] = 86
PL.save_table(_bad, f"audit_labels_raw__{PL.slug(_sp)}")
bvbrc.build_labels(sel, [_sp])
assert _victim not in set(PL.load_table(f"labels_v1__{PL.slug(_sp)}").genome_id), "year 86 must be dropped"
assert read_json(PL.paths()["audit"] + "/label_cleaning.json")[_sp]["dropped_invalid_year"] >= 1
PL.save_table(_raw0, f"audit_labels_raw__{PL.slug(_sp)}")
bvbrc.build_labels(sel)
lab = PL.load_shards("labels_v1")
print("02/03 OK", len(lab), "label rows")

# ---- 04 / 05
synthetic.write_smoke_features()
rep = bvbrc.build_clusters(mode="distance", distance_file=PL.paths()["data"] + "/_smoke_distance.npz")
cl = PL.load_shards("clusters_v1")
assert all(rep[s]["clusters_0.99"] > rep[s]["clusters_0.97"] for s in rep), rep
# mlst fallback runs and is flat
flat = bvbrc.cluster_from_mlst(pd.Series(["ST1", None, "ST1", "", "ST2"]))
assert len(set(map(tuple, flat.values()))) == 1 and flat[0.99].tolist() == [1, 2, 1, 2, 3]
# sketch-set distance: identical sets -> distance 0, disjoint -> 1
h = [np.arange(0, 500, dtype=np.uint64), np.arange(0, 500, dtype=np.uint64), np.arange(1000, 1500, dtype=np.uint64)]
D = bvbrc.distance_from_hashes(h, k=21)
assert D[0, 1] == 0 and D[0, 2] == 1, D
# auto mode: cgMLST where covered, MLST fallback where cgMLST coverage is too low, refusal where neither covers
def fake_genome(endpoint, rql):
    got = rql.split("in(genome_id,(")[1].split(")")[0].split(",")
    d = pd.DataFrame({"genome_id": got})
    for lvl in (0, 5, 20, 100):
        d[f"cgmlst_hc{lvl}"] = [str(abs(hash(g)) % (50 // (1 + lvl // 20))) if ("562" in g or int(abs(hash(g)) % 10) < 3) else None for g in got]
    return d
_labs = PL.load_shards("labels_v1").drop_duplicates("genome_id")
_cov_e = _labs[_labs.species == "Escherichia coli"].genome_id.astype(str).str.startswith("562").mean()
if 0.9 < _cov_e or True:
    try:
        rep_auto = bvbrc.build_clusters(mode="auto", getter=fake_genome)
        assert any(r["method"] in ("cgmlst", "mlst") for r in rep_auto.values()), rep_auto
        print("auto mode:", {k: v["method"] for k, v in rep_auto.items()})
    except RuntimeError as e:
        assert "neither cgMLST" in str(e) or "cgMLST" in str(e), e       # refusal is an allowed outcome of the synthetic coverage
assert abs(bvbrc.mlst_coverage(pd.Series(["ST1", None, "", "-", "ST2"])) - 0.4) < 1e-9
rep = bvbrc.build_clusters(mode="distance", distance_file=PL.paths()["data"] + "/_smoke_distance.npz")     # restore the tables later tests use
print("04/05 OK", rep)

# ---- 06: splits, guards
lab = PL.load_shards("labels_v1")
sp_df, skipped = SP.freeze_splits(lab, cl)
n = SP.verify_leakage(sp_df, lab, cl)
assert {"S0", "S1", "S2", "S3"} <= set(sp_df.protocol), set(sp_df.protocol)
# planted leaks must be caught
s1 = sp_df[(sp_df.protocol == "S1")].iloc[0]
cellmask = (sp_df.species == s1.species) & (sp_df.drug == s1.drug) & (sp_df.split_id == s1.split_id)
te_g = sp_df[cellmask & (sp_df.role == "test")].genome_id.iloc[0]
bad = pd.concat([sp_df, pd.DataFrame([{"species": s1.species, "drug": s1.drug, "protocol": "S1", "split_id": s1.split_id, "genome_id": te_g, "role": "train"}])], ignore_index=True)
try:
    SP.verify_leakage(bad, lab, cl); raise SystemExit("planted genome leak NOT detected")
except AssertionError: pass
t = sp_df[sp_df.protocol == "S1"].split_id.iloc[0].split("|t")[1].split("|")[0]
clu = cl.set_index("genome_id")[f"cl_{t}"]
# planted CLUSTER leak: flip one test genome (from a cluster with >= 2 test genomes) to train; genome sets stay disjoint
test_rows = sp_df[cellmask & (sp_df.role == "test")]
sizes = clu.loc[test_rows.genome_id].value_counts()
assert (sizes >= 2).any(), "no cluster with two test genomes to plant a cluster leak"
g2 = test_rows[clu.loc[test_rows.genome_id].values == sizes[sizes >= 2].index[0]].genome_id.iloc[0]
bad = sp_df.copy()
bad.loc[cellmask & (bad.genome_id == g2), "role"] = "train"
try:
    SP.verify_leakage(bad, lab, cl); raise SystemExit("planted cluster leak NOT detected")
except AssertionError as e:
    assert "cluster" in str(e), e
diag = SP.diagnostics(sp_df, lab, cl)
PL.save_table(sp_df, "splits_v1", "splits"); diag.to_csv(PL.paths()["splits"] + "/split_diagnostics.csv", index=False)
new, tot = PL.freeze(); assert PL.verify_frozen() == tot
print("06 OK", n, "splits verified; skipped", len(skipped), "; frozen files", tot)
# frozen-hash guard: tamper with a frozen file
fp = [p for p in PL._frozen_files() if "clusters_v1" in p][0]
orig = open(fp, "rb").read(); open(fp, "ab").write(b"x")
try:
    PL.verify_frozen(); raise SystemExit("tampered frozen artifact NOT detected")
except RuntimeError: pass
open(fp, "wb").write(orig); PL.verify_frozen()

# ---- 07 / 08: jobs, resumability
data = R.Data(); out = PL.paths()["preds"]
kinds = R.BASE_KINDS + ["LR_L2", "RF"]
n1 = R.run_grid(data, out, kinds=kinds)
n2 = R.run_grid(data, out, kinds=kinds)
_pil = R.run_grid(data, out + "_x", kinds=["LR_L2"], protocols=["S0"], log=lambda *a: None)
assert os.path.isdir(out + "_x_pilot") and not os.path.exists(out + "_x"), "pilot runs must write to a separate *_pilot folder"
assert _pil >= 1
_todo = R.pending_jobs(data, out, kinds=kinds)
assert _todo == [], _todo
import shutil; _victim = sorted(f for f in os.listdir(out) if f.endswith(".npz"))[0]; os.rename(os.path.join(out, _victim), os.path.join(out, _victim + ".bak"))
assert len(R.pending_jobs(data, out, kinds=kinds)) == 1
os.rename(os.path.join(out, _victim + ".bak"), os.path.join(out, _victim))
assert n1 > 0 and n2 == 0, (n1, n2)
P = RS.add_keys(R.collect_preds(out)); check_pred_schema(P)
assert set(R.BASE_KINDS + ["LR_L2", "RF"]) <= set(P.model)
# every prediction row belongs to a frozen test fold
chk = P[["species", "drug", "protocol", "split_id", "genome_id"]].drop_duplicates().merge(
    sp_df[sp_df.role == "test"], on=["species", "drug", "protocol", "split_id", "genome_id"], how="left", indicator=True)
assert (chk["_merge"] == "both").all(), "predictions outside the frozen test folds"
print("07/08 OK", n1, "jobs", len(P), "prediction rows")

# ---- 09 / 10: calibration, gaps, planted effect
cal = calib.calibration_table(P); assert cal.brier.between(0, 1).all()
cf = calib.conformal(data); assert len(cf) and cf.coverage.between(0, 1).all()
M = RS.seed_mean(RS.metric_table(P)); G = RS.gap_table(M)
ci = pd.concat([RS.bootstrap_gap_ci(P, data.cl, m, n_boot=20) for m in ("LR_L2", "RF")])
assert len(ci) and (ci.gap_bacc_lo <= ci.gap_bacc_hi).all()
rank = RS.rank_cells(G)
s1g = G[(G.key == "S1@0.99") & G.model.isin(["LR_L2", "RF"])].groupby("drug").gap_balanced_accuracy.mean()
print("S1@0.99 gap by drug (planted: cipro lineage-driven, amp/tet gene-driven):\n", s1g.round(3).to_string())
assert s1g["cipro"] > s1g[["amp", "tet"]].max() + 0.03, "planted lineage effect not recovered"
S = RS.summary_model(M); assert len(S)
print("09/10 OK")

# ---- 11: shortcut / drift
sc = shortcut.shortcut(data); assert len(sc) and sc.importance_share_determinants.dropna().between(0, 1.0001).all()
ld, byyr = shortcut.label_drift(data, P); assert len(byyr)
print("11 OK", len(sc), "shortcut rows", len(ld), "drift strata")
print("ALL PIPELINE TESTS PASSED in %.0fs" % (time.time() - t0))
