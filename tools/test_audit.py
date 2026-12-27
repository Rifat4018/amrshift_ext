"""Tests the BV-BRC-facing logic (audit filters, gene features, sketch / resume / too-slow refusal) against a FAKE API that has
PLANTED defects. It proves the filters count what was planted; it does NOT prove that the fake schema equals the real BV-BRC schema
(field names are from memory: notebook 02 prints the real ones). Usage: python tools/test_audit.py"""
import os, sys, tempfile, time
HERE = os.path.dirname(os.path.abspath(__file__)); PKG = os.path.dirname(HERE); sys.path.insert(0, PKG)
tmp = tempfile.mkdtemp(prefix="amr_audit_")
os.environ["RP_WORK"] = os.path.join(tmp, "work"); os.environ["RP_INPUT"] = os.path.join(tmp, "input"); os.environ["RP_SMOKE"] = "0"
os.makedirs(os.environ["RP_WORK"]); os.makedirs(os.environ["RP_INPUT"])
import numpy as np, pandas as pd
import config as cfg
from rp_utils import ensure_dirs
import pipeline as PL, bvbrc
ensure_dirs(cfg.ROOT, cfg.SUBDIRS)
cfg.MIN_N, cfg.MIN_DRUGS = 60, 1

# ------------------------------------------------------------------ fake API with planted defects
rng = np.random.RandomState(0)
N = 200
gids = [f"562.{i}" for i in range(1, N + 1)]              # includes "562.30", "562.100": trailing zeros must stay text
quality = np.where(np.arange(N) < 10, "Poor", "Good")      # 10 poor genomes
year = [str(2010 + i % 10) if i >= 20 else "" for i in range(N)]       # first 20 genomes lack a year
country = [["USA", "UK", "India"][i % 3] for i in range(N)]
gen = pd.DataFrame({"genome_id": gids, "genome_name": "Escherichia coli K-12", "genome_quality": quality,
                    "collection_year": year, "isolation_country": country, "mlst": [f"ST{i % 7}" for i in range(N)]})
rows = []
for i, g in enumerate(gids):
    rows.append({"genome_id": g, "genome_name": "Escherichia coli", "antibiotic": "Ampicillin",
                 "resistant_phenotype": "Resistant" if i % 2 == 0 else "Susceptible", "evidence": "Laboratory Method",
                 "laboratory_typing_method": "Broth dilution", "testing_standard": "CLSI"})
amr = pd.DataFrame(rows)
# planted: 15 Intermediate, 12 computational rows, 3 conflicting pairs (same genome-drug, both labels, both lab), 1 exact duplicate
amr.loc[100:114, "resistant_phenotype"] = "Intermediate"
amr.loc[120:131, "evidence"] = "Computational Method"
extra = [dict(amr.loc[i], resistant_phenotype="Susceptible" if amr.loc[i, "resistant_phenotype"] == "Resistant" else "Resistant") for i in (140, 141, 142)]
dup = [dict(amr.loc[150])]
amr = pd.concat([amr, pd.DataFrame(extra), pd.DataFrame(dup)], ignore_index=True)
sp = pd.DataFrame([{"genome_id": g, "property": "Antibiotic Resistance", "gene": "blaTEM-1", "antibiotics": ["ampicillin"], "antibiotics_class": ["beta-lactam"]}
                   for g in gids[::2]] + [{"genome_id": gids[40], "property": "Antibiotic Resistance", "gene": "tetA", "antibiotics": [], "antibiotics_class": "tetracycline;other"}])
calls = []

def fake(endpoint, rql, select=None, **kw):
    calls.append(endpoint)
    if endpoint == "genome_amr":
        return amr.copy()
    if endpoint == "genome":
        ids = rql.split("in(genome_id,(")[1].split(")")[0].split(",")
        return gen[gen.genome_id.isin(ids)].copy()
    if endpoint == "sp_gene":
        ids = rql.split("in(genome_id,(")[1].split(")")[0].split(",")
        return sp[sp.genome_id.isin(ids)].copy()
    raise AssertionError(endpoint)

# ------------------------------------------------------------------ audit_species counts exactly the planted defects
df, log = bvbrc.audit_species("Escherichia coli", "Escherichia*coli*", fake)
assert log["raw_rows"] == N + 4, log["raw_rows"]
assert log["after_lab_evidence"] == N + 4 - 12, log                       # 12 computational rows removed
assert log["intermediate_rows"] == 15, log["intermediate_rows"]
assert log["after_RS_only"] == N + 4 - 12 - 15, log
# poor-quality genomes (first 10, ids 1..10) lose their rows; overlap with planted rows: none (planted rows start at index 100)
assert log["after_quality_good"] == N + 4 - 12 - 15 - 10, log
assert log["conflicting_rows_dropped"] == 6, log            # 3 pairs x 2 rows
assert log["after_dedup"] == (N + 4 - 12 - 15 - 10 - 6) - 1, log            # exact duplicate collapsed
assert df.genome_id.map(type).eq(str).all() and "562.30" in set(df.genome_id) and "562.100" in set(df.genome_id)
assert df.y.isin([0, 1]).all() and not df.duplicated(["genome_id", "drug"]).any()
assert log["with_year_and_country"] == int(df.has_time_geo.sum()) and (~df.has_time_geo).sum() >= 10       # genomes 11..20 have no year
cell = bvbrc.drug_table(df)
assert list(cell.index) == ["ampicillin"] and cell.loc["ampicillin", "passes"], cell
print("audit filters count the planted defects exactly:", {k: v for k, v in log.items() if isinstance(v, int)})

# ------------------------------------------------------------------ run_audit writes everything, selection, labels
go = bvbrc.run_audit(["Escherichia coli"], getter=fake)
assert go["species"]["Escherichia coli"]["go"], go
sel = bvbrc.choose_selection(go)
assert sel == {"Escherichia coli": ["ampicillin"]}
assert bvbrc.choose_selection(go, {"Escherichia coli": ["x"]}) == {"Escherichia coli": ["x"]}
bvbrc.build_labels(sel)
lab = PL.load_shards("labels_v1")
assert lab.has_time_geo.all() if "has_time_geo" in lab else lab[["year", "country"]].notna().all().all()
assert {"562.30", "562.100"} <= set(lab.genome_id)
assert os.path.exists(PL.paths()["audit"] + "/go_no_go.json") and os.path.exists(PL.paths()["audit"] + "/data_provenance.csv")
print("run_audit + build_labels OK;", len(lab), "labelled rows")

# ------------------------------------------------------------------ gene features and gene -> drug map
feats, gm, info = bvbrc.fetch_gene_features(lab.genome_id.unique().tolist(), fake)
assert feats.genome_id.map(type).eq(str).all() and set(feats.genome_id) == set(lab.genome_id.unique())
assert "blaTEM-1" in feats.columns and feats.set_index("genome_id").loc["562.31", "blaTEM-1"] == 1 and feats.set_index("genome_id").loc["562.30", "blaTEM-1"] == 0
assert set(gm.loc[gm.gene == "blaTEM-1", "drug"]) == {"ampicillin"} and set(gm.loc[gm.gene == "tetA", "antibiotic_class"]) == {"tetracycline", "other"}
print("gene features OK:", feats.shape)

# ------------------------------------------------------------------ sketch: resume, failure handling, too-slow refusal
ids = lab.genome_id.unique().tolist()[:60]
hs = lambda g: np.sort(np.random.RandomState(abs(hash(g)) % (2 ** 31)).choice(10 ** 6, 300, replace=False)).astype(np.uint64)
store_path = os.path.join(tmp, "sk.pkl")
st, done = bvbrc.sketch_species(ids, store_path, sketcher=hs, time_budget_h=1e-12)         # budget exhausted immediately
assert not done and len(st) <= 1
calls2 = []
def counting(g): calls2.append(g); return hs(g)
st, done = bvbrc.sketch_species(ids, store_path, sketcher=counting, time_budget_h=1)
assert done and len(st) == 60
n_before = len(calls2)
st, done = bvbrc.sketch_species(ids, store_path, sketcher=counting, time_budget_h=1)
assert done and len(calls2) == n_before, "resume must not refetch finished genomes"
def flaky(g): raise RuntimeError("boom") if g == ids[5] else None
smoke = bvbrc.stream_smoke_test(ids, lambda g: (time.sleep(0.02), hs(g))[1], n=10)
assert smoke["ok"] == 10 and smoke["projected_hours"] > 0
cfg.STREAM_MAX_HOURS = 1e-9
try:
    bvbrc.build_clusters(mode="sketch", getter_sketcher=lambda g: (time.sleep(0.01), hs(g))[1]); raise SystemExit("too-slow streaming was NOT refused")
except RuntimeError as e:
    assert "mlst" in str(e).lower()
print("sketch resume / refusal OK")
# ---- cgMLST lineage mode and the gene-query probe (fake getter; real field names are unverified)
ids_c = [f"7.{i}" for i in range(1, 41)]
def fake_genome(endpoint, rql):
    assert endpoint == "genome"
    got = rql.split("in(genome_id,(")[1].split(")")[0].split(",")
    d = pd.DataFrame({"genome_id": got})
    for lvl in (0, 5, 20, 100):
        d[f"cgmlst_hc{lvl}"] = [str(int(g.split(".")[1]) // max(1, (1 + lvl // 5))) if int(g.split(".")[1]) % 13 else None for g in got]
    return d
hc, info = bvbrc.fetch_cgmlst(ids_c, fake_genome)
assert info["levels_found"] == [0, 5, 20, 100] and hc.genome_id.tolist() == ids_c
cl, ci = bvbrc.cluster_from_cgmlst(hc, ids_c)
n = [len(set(cl[t])) for t in (0.999, 0.995, 0.99, 0.97)]
assert n == sorted(n, reverse=True) and ci["levels_used"][0.999] == 0 and 0.9 < ci["coverage"] < 1.0, (n, ci)
try:
    bvbrc.fetch_cgmlst(ids_c, lambda e, r: pd.DataFrame({"genome_id": ids_c, "mlst": "ST1"})); raise SystemExit("missing cgMLST fields were NOT refused")
except RuntimeError as e:
    assert "cgMLST" in str(e)
try:
    bvbrc.probe_gene_query(ids_c, lambda e, r: pd.DataFrame()); raise SystemExit("empty sp_gene probe was NOT refused")
except RuntimeError as e:
    assert "probe" in str(e)
# non-nested raw levels (missing at the finest level only; a fine cluster spanning two coarse ones) must not crash and must come out nested
hc2 = pd.DataFrame({"genome_id": ["a", "b", "c", "d"], "hc0": [None, "1", "1", "2"], "hc5": ["x", "x", "y", "y"], "hc20": ["p", "p", "p", "p"], "hc100": ["q", "q", "q", "q"]})
cl2, ci2 = bvbrc.cluster_from_cgmlst(hc2, ["a", "b", "c", "d"])
d2 = pd.DataFrame({f"cl_{t}": v for t, v in cl2.items()}); bvbrc.check_nested(d2)
assert ci2["nesting_violations_repaired"][0.999] >= 1 and ci2["coverage"] == 0.75, ci2
# gene features: rows with an empty gene name must NOT become one junk feature; drugs are unioned over rows
def fake_sp(e, r):
    return pd.DataFrame({"genome_id": ["1.1", "1.1", "1.2", "1.2", "1.3"], "gene": ["tetA", "", None, "nan", "tetA"],
                         "source_id": ["x", "NDM-1", "NDM-1", "", "x"], "product": ["p", "p", "p", "q", "p"],
                         "antibiotics": ["['tetracycline']", "['meropenem']", "['meropenem', 'imipenem']", None, "['doxycycline']"],
                         "antibiotics_class": [None] * 5})
f, gmap, inf = bvbrc.fetch_gene_features(["1.1", "1.2", "1.3"], fake_sp)
assert set(f.columns) == {"genome_id", "tetA", "NDM-1", "q"}, list(f.columns)
assert "nan" not in f.columns and "" not in f.columns
assert set(gmap[gmap.gene == "tetA"].drug) == {"tetracycline", "doxycycline"}, gmap
print("cgMLST + probe OK")
print("ALL AUDIT TESTS PASSED")
