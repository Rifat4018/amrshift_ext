"""Generate notebooks/00..12 (nbformat 4) with the standard header and bootstrap. Run: python tools/build_notebooks.py
The notebooks are thin: logic lives in the modules at the package root (bvbrc.py, splits.py, runner.py, rstats.py, ...)."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from nbbuild import BOOT, RESTORE, code, header, md, write_notebook  # noqa: E402

OUT = os.path.join(PKG, "notebooks")
CODE_DS = "Your code dataset `amrshift-ext-code` (the CONTENTS of the amrshift_ext folder)."
NB = {}


def add(fname, cells, internet=False):
    NB[fname] = (cells, internet)


FIN = '''
ok = True
files = PL.write_stage("{nid}", ok, notes={notes}, config={{"smoke": cfg.SMOKE}})
print("stage manifest written:", len(files), "files tracked")
'''

# ============================================================================ 00
add("00_environment_and_resource_audit.ipynb", [
    header("00", "Environment and resource audit",
           "Measure what this Kaggle session really has (CPU, RAM, disk, internet, packages) and whether the BV-BRC API answers. Nothing is assumed.",
           [CODE_DS], "none needed (BV-BRC is queried live in notebook 02)",
           "Accelerator: None (CPU only). Internet: **On** (needed to reach BV-BRC; Kaggle may ask you to verify your phone number first). Persistence: Files only.",
           "About 1 minute.", ["manifests/environment_manifest.json", "audit/api_preflight.json"],
           "The last cell prints a recommendation block. Every line must say OK before you start notebook 02. If the API pre-flight fails, nothing downstream can run.",
           "Re-run. If the pre-flight fails with an HTTP error, send me the printed message; do not edit endpoint names blindly.",
           "01 (literature gate), then 02."),
    md("## 0. Bootstrap"), code(BOOT), code(RESTORE),
    md("## 1. Environment audit"),
    code('''
from rp_utils import env_audit, free_disk_gb, _can_connect
env = env_audit(packages=("numpy", "pandas", "scikit-learn", "scipy", "pyarrow", "lightgbm", "xgboost", "statsmodels", "sourmash", "requests"))
env["internet"]["www.bv-brc.org"] = _can_connect("www.bv-brc.org") if not cfg.SMOKE else None
print(json.dumps(env, indent=1))
write_json(os.path.join(cfg.ROOT, "manifests", "environment_manifest.json"), env)
'''),
    md("## 2. API pre-flight (two tiny queries; prints the real field names)"),
    code('''
import bvbrc
pre = {"skipped": "SMOKE: no network"} if cfg.SMOKE else {}
if not cfg.SMOKE:
    try:
        a = bvbrc.api_get("genome_amr", "eq(genome_name,Escherichia*coli*)", page=3, max_rows=3)
        g = bvbrc.api_get("genome", "eq(genome_name,Escherichia*coli*)", page=3, max_rows=3)
        pre = {"ok": True, "genome_amr_columns": list(a.columns), "genome_columns": list(g.columns), "genome_amr_sample": a.head(3).to_dict("records")}
        print("genome_amr columns:", list(a.columns)); print("genome columns:", list(g.columns))
    except Exception as e:
        pre = {"ok": False, "error": repr(e)[:400]}
        print("API PRE-FLIGHT FAILED:", pre["error"])
write_json(os.path.join(P["audit"], "api_preflight.json"), pre)
'''),
    md("## 3. Recommendation"),
    code('''
need = {"pyarrow (parquet; csv.gz fallback exists)": env["packages"].get("pyarrow"), "scikit-learn": env["packages"].get("scikit-learn"),
        "scipy": env["packages"].get("scipy"), "sourmash (only for lineage mode 'sketch')": env["packages"].get("sourmash"),
        "lightgbm (optional model)": env["packages"].get("lightgbm"), "xgboost (optional model)": env["packages"].get("xgboost"),
        "statsmodels (mixed-effects; OLS fallback exists)": env["packages"].get("statsmodels")}
for k, v in need.items(): print(("OK      " if v else "MISSING ") + k, v or "")
print("internet to BV-BRC:", env["internet"].get("www.bv-brc.org"), "| disk free GB:", env.get("disk_free_gb"), "| CPUs:", env.get("cpu_count"), "| RAM GB:", env.get("ram_gb"))
if not cfg.SMOKE and not pre.get("ok"): print("!! STOP: Settings -> Internet must be ON and the API pre-flight must succeed.")
if not env["packages"].get("sourmash"): print("note: run `!pip install sourmash` in notebook 05 if you use MODE = 'sketch'.")
PL.write_stage("00", True, notes=["environment audit"], config={"smoke": cfg.SMOKE})
'''),
], internet=True)

# ============================================================================ 01
add("01_literature_and_novelty_audit.ipynb", [
    header("01", "Literature and novelty gate",
           "The plan rates novelty as moderate and its main competitor claim ('a closely matching nanopore AMR benchmark published 3 November 2026') comes from other AIs and is UNVERIFIED. "
           "This notebook does not search for you: it keeps the reading log honest. It prints a READY / NOT READY gate from `literature/lit_entries.csv`, which you fill after reading papers.",
           [CODE_DS, "Optional: output of an earlier run of this notebook (carries your lit_entries.csv)."], "none",
           "Accelerator: None. Internet: Off.", "Seconds.", ["literature/lit_entries.csv", "literature/lit_gate.json"],
           "READY needs at least 10 rows read at FULLTEXT_READ or TARGETED_FULLTEXT level and a written verdict file literature/novelty_verdict.md. NOT READY is the expected first result.",
           "Re-run; the CSV is only created when missing.", "02. You may start 02 while this is NOT READY (it only reads BV-BRC counts); do not commit Kaggle quota to 06-12 before this is READY."),
    md("## 0. Bootstrap"), code(BOOT), code(RESTORE),
    md("## 1. Reading log"),
    code('''
import pandas as pd
fp = os.path.join(P["literature"], "lit_entries.csv")
COLS = ["key", "title", "year", "venue_or_arxiv", "evidence_level", "covers_lineage_split", "covers_time_split", "covers_geography_split",
        "lab_only_labels", "calibration_under_shift", "breakpoint_label_drift", "rule_based_baseline", "species_drugs", "notes"]
if not os.path.exists(fp):
    pd.DataFrame(columns=COLS).to_csv(fp, index=False); print("created empty", fp)
L = pd.read_csv(fp)
print(len(L), "entries")
print("""Search these (WebSearch / Google Scholar), then add one row per paper you actually read.
 evidence_level in {FULLTEXT_READ, TARGETED_FULLTEXT, ABSTRACT_ONLY, NOT_READ}
 queries:
  - phylogeny-aware / lineage-held-out cross-validation antimicrobial resistance prediction
  - temporal validation genotype-to-phenotype AMR machine learning
  - geographic generalization AMR prediction country held out
  - BV-BRC AMR phenotype machine learning benchmark
  - nanopore AMR benchmark (verify the 3 November 2026 claim, or drop it)
  - breakpoint change CLSI EUCAST label drift AMR machine learning""")
'''),
    md("## 2. Gate"),
    code('''
read = L[L.evidence_level.isin(["FULLTEXT_READ", "TARGETED_FULLTEXT"])] if len(L) else L
verdict = os.path.exists(os.path.join(P["literature"], "novelty_verdict.md"))
gate = {"entries": int(len(L)), "read_at_fulltext_level": int(len(read)), "verdict_file": verdict,
        "status": "READY" if len(read) >= 10 and verdict else "NOT READY", "utc": utcnow()}
write_json(os.path.join(P["literature"], "lit_gate.json"), gate)
print(gate)
print("Wording rule: write 'not found in the work reviewed', never 'first' or 'novel', until every close paper is read.")
PL.write_stage("01", True, notes=[gate["status"]], config={})
'''),
])

# ============================================================================ 02
add("02_bvbrc_count_audit.ipynb", [
    header("02", "BV-BRC count audit and go / no-go (plan B00)",
           "Query BV-BRC with pagination, print the REAL schemas and value counts, apply the inclusion rules (laboratory evidence only, Resistant / Susceptible only, genome quality Good, conflicting labels dropped, year and country required), "
           "and count isolates per species x drug x phenotype x year x country x typing method x testing standard. Writes `go_no_go.json`. Every number comes from the API response.",
           [CODE_DS, "Output of notebook 00 (optional)."], "none (queried live; check BV-BRC data-use terms before publishing - recorded in audit/data_provenance.csv as NOT CHECKED)",
           "Accelerator: None. Internet: **On**. Persistence: Files only.",
           "Minutes to about an hour per species (estimate, not measured: depends on API speed and the number of AMR rows). Set SPECIES to one name to split across accounts.",
           ["audit/go_no_go.json", "audit/counts_<species>_per_drug.csv", "audit/counts_<species>_by_year.csv", "audit/counts_<species>_by_country.csv",
            "audit/counts_<species>_by_<method|standard>.csv", "audit/data_provenance.csv", "data/audit_labels_raw__<species>.parquet"],
           "Read the printed field names FIRST. If a column the code needs is missing, the notebook stops with the columns present; send me that message instead of guessing. "
           "Then read the per-drug table: the gate is n >= MIN_N and minority >= MIN_MINOR_FRAC on genomes with year AND country, and >= MIN_DRUGS drugs per species.",
           "Re-run (queries are repeated; nothing is cached).", "03 for the GO species. Send me audit/go_no_go.json and the counts CSVs before choosing species and drugs."),
    md("## 0. Bootstrap"), code(BOOT), code(RESTORE),
    code('''
import bvbrc
SPECIES = None        # e.g. ["Escherichia coli"] to audit one species on this account; None = all four candidates
'''),
    md("## 1. Audit"),
    code('''
if cfg.SMOKE:
    import synthetic
    synthetic.write_smoke_audit(); go = read_json(os.path.join(P["audit"], "go_no_go.json")); print("SMOKE: SYNTHETIC audit written")
else:
    with REG.run("02_count_audit", kind="audit"):
        go = bvbrc.run_audit(SPECIES)
'''),
    md("## 2. Decision table"),
    code('''
import pandas as pd
rows = []
for sp, v in go["species"].items():
    lg = v.get("log", {})
    rows.append({"species": sp, "raw_amr_rows": lg.get("raw_rows"), "after_lab_evidence": lg.get("after_lab_evidence"), "after_dedup": lg.get("after_dedup"),
                 "with_year_and_country": lg.get("with_year_and_country"), "drugs_passing": v["n_drugs_passing"], "GO": v["go"], "drugs": ", ".join(v["drugs_passing"])})
print(pd.DataFrame(rows).to_string(index=False))
print("GO species:", [r["species"] for r in rows if r["GO"]])
print("Check: if after_lab_evidence is a small share of raw rows, the 'laboratory-only labels' premise is weak for that species.")
assert any(r["GO"] for r in rows), "no species passes the gate: see plan section 10 (drop the species or merge drug classes)"
PL.write_stage("02", True, notes=["GO: " + ", ".join(r["species"] for r in rows if r["GO"])], config={"min_n": cfg.MIN_N, "min_minor": cfg.MIN_MINOR_FRAC, "min_drugs": cfg.MIN_DRUGS})
'''),
], internet=True)

# ============================================================================ 03
add("03_labels_and_metadata.ipynb", [
    header("03", "Final label table (plan B01)",
           "Turn the audited rows into the frozen-to-be label table `labels_v1`: only the selected drugs of the GO species, genomes with year and country, no duplicates, labels 0/1 without NaN.",
           [CODE_DS, "Output of notebook 02."], "none", "Accelerator: None. Internet: Off.", "Under a minute.",
           ["data/labels_v1__<species>.parquet", "configs/selection.json"],
           "The printed table lists isolates and resistant share per species x drug. The assertions fail loudly on NaN labels or duplicate genome-drug pairs.",
           "Re-run.", "04 (resistance-gene features) and 05 (lineage), in either order."),
    md("## 0. Bootstrap"), code(BOOT), code(RESTORE),
    code('''
import bvbrc
SPECIES = None                 # one species per account if you split the work, e.g. ["Escherichia coli"]
# WRITTEN DECISION (2026-11-06, after reading notebook 02): 24 species x drug cells instead of all 65 that pass the count gate.
# Rule: drug passes the gate AND geography flag is OK (>=3 countries with >=100 isolates) AND n >= ~1,000; one drug per
# near-redundant pair (e.g. ceftazidime but not also cefotaxime/ceftriaxone, cefoxitin but not also oxacillin); a mix of
# gene-determined (ampicillin, cefoxitin, tetracycline) and point-mutation-driven drugs (ciprofloxacin) so the known failure of the
# gene lookup is visible and reported. Set to None to build every passing drug.
SELECTION_OVERRIDE = {
    "Escherichia coli": ["ampicillin", "ciprofloxacin", "gentamicin", "ceftazidime", "trimethoprim/sulfamethoxazole", "amoxicillin/clavulanic acid"],
    "Klebsiella pneumoniae": ["ciprofloxacin", "gentamicin", "trimethoprim/sulfamethoxazole", "meropenem", "ceftazidime"],
    "Staphylococcus aureus": ["erythromycin", "clindamycin", "gentamicin", "tetracycline", "ciprofloxacin", "cefoxitin"],
    "Salmonella enterica": ["ampicillin", "chloramphenicol", "ciprofloxacin", "tetracycline", "streptomycin", "trimethoprim/sulfamethoxazole", "ceftriaxone"],
}
'''),
    code('''
go = read_json(os.path.join(P["audit"], "go_no_go.json"))
selection = bvbrc.choose_selection(go, None if cfg.SMOKE else SELECTION_OVERRIDE)   # the 24-cell override is for the real data; the synthetic smoke data has other species
print("selection:", selection)
summary = bvbrc.build_labels(selection, SPECIES)
import pandas as pd
print(pd.json_normalize(summary).T.to_string() if summary else "nothing built")
assert summary, "no labels built"
cl = read_json(os.path.join(P["audit"], "label_cleaning.json"))
print(pd.DataFrame({k: {kk: vv for kk, vv in v.items() if kk != "countries"} for k, v in cl.items()}).T.to_string())
print("Read the country lists above: if the same country appears under two spellings, set cfg.COUNTRY_ALIASES and re-run this notebook.")
PL.write_stage("03", True, notes=[f"override={bool(SELECTION_OVERRIDE)}"], config={"selection": selection})
'''),
])

# ============================================================================ 04
add("04_gene_features.ipynb", [
    header("04", "Resistance-gene features (plan B02)",
           "Pull BV-BRC specialty-gene annotations (property 'Antibiotic Resistance') for every labelled genome and build the binary presence matrix plus a gene -> drug / class map taken from the annotation itself. "
           "Reports coverage (genomes with zero annotated genes) and the known limitation: chromosomal point mutations are mostly not captured.",
           [CODE_DS, "Output of notebook 03."], "none (queried live)", "Accelerator: None. Internet: **On**.",
           "Minutes to about an hour per species (estimate, not measured).",
           ["data/features_genes_v1__<species>.parquet", "data/gene_drug_map_v1__<species>.parquet", "audit/feature_coverage.json"],
           "Look at zero_gene_genomes per species and at which genes map to which drug. A drug with no annotated gene (R0 predicts all Susceptible) is listed in notebook 07. "
           "If sp_gene returns no rows or a different column name, the notebook prints the columns present: send me that.",
           "Re-run (queries repeat).", "05 if not done, then 06."),
    md("## 0. Bootstrap"), code(BOOT), code(RESTORE),
    code('''
import bvbrc, synthetic
SPECIES = None
'''),
    code('''
if cfg.SMOKE:
    n = synthetic.write_smoke_features(); print("SMOKE: SYNTHETIC features,", n, "rows"); cov = {}
else:
    with REG.run("04_gene_features", kind="features"):
        cov = bvbrc.build_features(SPECIES)
print(json.dumps(cov, indent=1, default=str)[:3000])
PL.write_stage("04", True, notes=["limitation: point mutations not captured"], config={})
'''),
], internet=True)

# ============================================================================ 05
add("05_sketch_and_cluster.ipynb", [
    header("05", "Lineage: stream-and-sketch, distances, hierarchical clusters (plan B03)",
           "Group genomes into lineages at four thresholds (0.999 / 0.995 / 0.99 / 0.97 ANI-like). MODE = 'auto' (default) reads precomputed cgMLST hierarchical-cluster levels from the genome table (seconds, nested, needs >= 90% coverage per species). MODE = 'sketch' streams each genome FASTA from BV-BRC into a scaled MinHash (FASTA never stored), builds a (1 - ANI) matrix and cuts one average-linkage dendrogram "
           "(so clusters are nested). It first smoke-tests 20 genomes and REFUSES to continue if the projected time exceeds STREAM_MAX_HOURS. MODE = 'mlst' is the fallback (sequence type from metadata; flat, no threshold sensitivity).",
           [CODE_DS, "Output of notebook 03."], "none (genomes streamed live in 'sketch' mode)", "Accelerator: None. Internet: **On** for 'sketch', Off for 'mlst'. Run `!pip install sourmash` first for 'sketch'.",
           "'sketch': hours (the smoke test prints the projection - decide from that); resumable, stops after TIME_BUDGET_H. 'mlst': seconds.",
           ["data/clusters_v1__<species>.parquet", "data/distance_<species>.npz", "data/sketches_<species>.pkl", "audit/cluster_method.json"],
           "Cluster counts must DEcrease from 0.999 to 0.97. Nesting is asserted. If the smoke test says too slow, switch MODE to 'mlst' and write that in the paper.",
           "Re-run: sketches already fetched are kept in data/sketches_<species>.pkl and skipped.", "06 (needs 03, 04 and 05 for every species, from every account)."),
    md("## 0. Bootstrap"), code(BOOT), code(RESTORE),
    code('''
import bvbrc
SPECIES = None
MODE = "auto"        # "auto" = cgMLST per species, falling back to flat MLST where cgMLST covers < 90% | "cgmlst" | "sketch" | "mlst"
if cfg.SMOKE: MODE = "distance"     # SYNTHETIC distance matrix
'''),
    code('''
# !pip install -q sourmash      # uncomment in Kaggle for MODE = "sketch"
with REG.run("05_lineage", kind="lineage", config={"mode": MODE}):
    rep = bvbrc.build_clusters(SPECIES, MODE, distance_file=os.path.join(P["data"], "_smoke_distance.npz"))
import pandas as pd
print(pd.DataFrame(rep).T.to_string())
assert rep, "no species clustered (sketching incomplete? run again)"
assert all(r["method"] in ("cgmlst", "mlst", "sketch", "distance") for r in rep.values()), "stale code dataset? method should be cgmlst / mlst / sketch, got " + str({k: v["method"] for k, v in rep.items()})
for sp, r in rep.items():
    assert r["clusters_0.999"] >= r["clusters_0.97"], (sp, r)
PL.write_stage("05", True, notes=[f"mode={MODE}"], config={"mode": MODE})
'''),
], internet=True)

# ============================================================================ 06
add("06_freeze_splits.ipynb", [
    header("06", "Freeze splits S0-S4 and leakage guards (plan B04)",
           "Merge the per-species outputs of 03-05, build S0 (random), S1 (lineage-held-out at 4 thresholds), S2 (time-forward, rolling origins), S2c (S2 with near-clones removed), S3 (leave-one-country-out) and S4 (lineage + time). "
           "All protocols of a cell use the same genomes (year and country present). Runs the leakage assertions, then FREEZES labels, clusters, features and splits (sha256 recorded). Refuses to run twice.",
           [CODE_DS, "Outputs of 03, 04, 05 for ALL species (attach every account's output)."], "none", "Accelerator: None. Internet: Off.",
           "Minutes.", ["splits/splits_v1.parquet", "splits/split_diagnostics.csv", "splits/split_skipped.csv", "manifests/frozen_configs.json"],
           "Read split_skipped.csv: eligibility rules (>= MIN_TRAIN_PER_CLASS / MIN_TEST_PER_CLASS per class, S2 origin sizes, S3 country size) can remove most S2c / S4 / S3 splits; report that. "
           "The leakage assertions raise on any genome, cluster, time or country leak.",
           "If it stops with 'splits_v1 already exist', that is the guard working: attach the earlier output instead of regenerating.", "07 and 08 (any account, any order)."),
    md("## 0. Bootstrap"), code(BOOT), code(RESTORE),
    code('''
import pandas as pd, splits as SP
assert not PL.table_exists("splits_v1", "splits"), "splits_v1 already exists: frozen artifacts are never regenerated"
lab, cl, fe = PL.load_shards("labels_v1"), PL.load_shards("clusters_v1"), PL.load_shards("features_genes_v1")
sp_l, sp_c, sp_f = set(lab.species), set(cl.species), set(fe.species)
assert sp_l == sp_c == sp_f, f"species differ between labels {sp_l}, clusters {sp_c}, features {sp_f}: attach the outputs of every account"
assert set(lab.genome_id) <= set(cl.genome_id) and set(lab.genome_id) <= set(fe.genome_id), "some labelled genomes lack a cluster or a feature row"
print("species:", sorted(sp_l), "| labelled rows:", len(lab))
'''),
    code('''
sp_df, skipped = SP.freeze_splits(lab, cl)
n = SP.verify_leakage(sp_df, lab, cl)
diag = SP.diagnostics(sp_df, lab, cl)
print(n, "splits passed the leakage guards")
print(diag.groupby(["species", "drug", "protocol"]).size().unstack("protocol").fillna(0).astype(int).to_string())
print("skipped by eligibility rules:", len(skipped)); print(skipped.groupby(["protocol"]).size().to_string() if len(skipped) else "")
'''),
    code('''
PL.save_table(sp_df, "splits_v1", "splits")
diag.to_csv(os.path.join(P["splits"], "split_diagnostics.csv"), index=False); skipped.to_csv(os.path.join(P["splits"], "split_skipped.csv"), index=False)
new, total = PL.freeze(); print("frozen artifacts recorded:", new, "new,", total, "total"); print("verify:", PL.verify_frozen(), "files OK")
PL.write_stage("06", True, notes=[f"{n} splits verified", f"{len(skipped)} skipped"], config={"folds": cfg.N_FOLDS, "S4_thresholds": cfg.S4_THRESHOLDS})
'''),
])

# ============================================================================ 07
add("07_baselines_R0_K0.ipynb", [
    header("07", "Baselines: rule-based lookup and lineage prior (plan B05)",
           "R0_drug / R0_class: Resistant if any gene annotated for that drug / class is present. K0_cluster: resistance rate of the test genome's lineage cluster in training. K0_nn: mean label of the 5 nearest training genomes (Jaccard). "
           "Predictions are stored per (cell, model) as .npz over all frozen splits.",
           [CODE_DS, "Output of notebook 06 (carries the frozen data and splits)."], "none", "Accelerator: None. Internet: Off.",
           "Minutes (K0_nn is the slowest).", ["results/preds/<species>__<drug>__<model>__s<seed>.npz"],
           "Run twice: the second run must report 0 jobs. Drugs for which the annotation has no gene are listed (R0 then predicts all Susceptible: a data limitation, not a model result).",
           "Re-run: finished jobs are skipped.", "08 (can run on another account in parallel); 09-12 need both."),
    md("## 0. Bootstrap"), code(BOOT), code(RESTORE),
    code('''
import runner as R
SPECIES = None
print("frozen artifacts verified:", PL.verify_frozen())
data = R.Data()
nogene = [(sp, d) for sp, d in data.cells(SPECIES) if not data.drug_genes(d, data.feats.columns)[0]]
print("cells with NO gene annotated for the drug (R0_drug predicts all S):", nogene)
'''),
    code('''
import time
with REG.run("07_baselines", kind="baselines"):
    n = R.run_grid(data, P["preds"], kinds=R.BASE_KINDS, species=SPECIES, time_budget_h=cfg.TIME_BUDGET_H)
print("jobs run this session:", n)
todo = R.pending_jobs(data, P["preds"], R.BASE_KINDS, SPECIES)
print("JOBS STILL PENDING:", len(todo), "-> COMPLETE" if not todo else "-> NOT COMPLETE: run this notebook again (attach this notebook's output + the 06 output); " + str(sorted({(a, b) for a, b, _, _ in todo})[:8]))
PL.write_stage("07", not todo, notes=[f"jobs={n}", f"pending={len(todo)}", f"cells without drug gene: {nogene}"], config={"kinds": R.BASE_KINDS})
'''),
])

# ============================================================================ 08
add("08_ml_models.ipynb", [
    header("08", "ML models across protocols and seeds (plan B06)",
           "LR_L1, LR_L2 (C tuned by grouped CV inside the training fold), RF, and LightGBM / XGBoost when installed. Features: binary gene presence restricted to genes seen in the training fold. "
           "Deterministic models run once (seed 11); stochastic ones run on every seed in cfg.SEEDS. One .npz per (cell, model, seed) with per-isolate predictions over all frozen splits.",
           [CODE_DS, "Output of notebook 06."], "none", "Accelerator: None (CPU). Internet: Off.",
           "Hours on real data (estimate: the synthetic dry run took about 0.5 minute per 3 models x 6 small cells, which does not extrapolate). Stops after TIME_BUDGET_H; re-run until it reports 0 jobs. Split with SPECIES / MODELS / PROTOCOLS across accounts.",
           ["results/preds/<species>__<drug>__<model>__s<seed>.npz"],
           "The score column must lie in [0, 1] and every prediction row must belong to a frozen test fold (checked in notebook 12). Models missing from the install (LGBM, XGB) are listed, not silently skipped.",
           "Re-run: finished jobs are skipped.", "09 once 07 and 08 are complete."),
    md("## 0. Bootstrap"), code(BOOT), code(RESTORE),
    code('''
import runner as R, models as M
SPECIES, MODELS, PROTOCOLS, DRUGS = None, None, None, None      # e.g. ["Escherichia coli"], ["RF"], ["S0", "S1"], ["ciprofloxacin"]. A PROTOCOLS subset is a PILOT: output goes to results/preds_pilot, never to the main folder.
print("frozen artifacts verified:", PL.verify_frozen())
avail = M.available_ml(); print("available learners:", avail, "| not installed:", sorted({"LGBM", "XGB"} - set(avail)))
data = R.Data()
'''),
    code('''
kinds = MODELS or avail
with REG.run("08_ml_models", kind="ml"):
    n = R.run_grid(data, P["preds"], kinds=kinds, species=SPECIES, drugs=DRUGS, protocols=PROTOCOLS, time_budget_h=cfg.TIME_BUDGET_H)
print("jobs run this session:", n, "(re-run until 0)")
todo = R.pending_jobs(data, (P["preds"] + "_pilot") if PROTOCOLS else P["preds"], kinds, SPECIES, DRUGS)
print("JOBS STILL PENDING:", len(todo), "-> COMPLETE" if not todo else "-> NOT COMPLETE: run this notebook again (attach this notebook's output + the 06 output); " + str(sorted({(a, b) for a, b, _, _ in todo})[:8]))
PL.write_stage("08", not todo, notes=[f"jobs={n}", f"pending={len(todo)}", f"models={kinds}"], config={"kinds": kinds, "seeds": list(cfg.SEEDS), "C_GRID": cfg.C_GRID, "RF_TREES": cfg.RF_TREES})
'''),
])

# ============================================================================ 09
add("09_calibration_and_conformal.ipynb", [
    header("09", "Calibration and conformal coverage (plan B07)",
           "Brier and ECE per cell x protocol x model from stored predictions, and split-conformal coverage under S2 / S3 / S4 (LR_L2 refit on 80% of each training fold, calibrated on 20%). Under shift, coverage below 1 - alpha is a finding.",
           [CODE_DS, "Outputs of 06, 07 and 08 (merge all prediction jobs in one attached output)."], "none", "Accelerator: None. Internet: Off.", "Minutes.",
           ["tables/calibration_by_cell.csv", "tables/conformal_coverage.csv"],
           "Brier must lie in [0, 1]. Compare mean coverage in S2 / S3 / S4 with the target printed in the table.", "Re-run.", "10."),
    md("## 0. Bootstrap"), code(BOOT), code(RESTORE),
    code('''
import runner as R, rstats as RS, calib, pandas as pd
print("frozen artifacts verified:", PL.verify_frozen())
data = R.Data()
_todo = R.pending_jobs(data, P["preds"])
assert not _todo, f"{len(_todo)} prediction jobs missing (e.g. {_todo[:3]}): finish 07 and 08 for every cell and attach ALL their outputs before 09-12"
Pr = RS.add_keys(R.collect_preds(P["preds"])); print(len(Pr), "prediction rows;", sorted(Pr.model.unique()))
cal = calib.calibration_table(Pr); cal.to_csv(os.path.join(P["tables"], "calibration_by_cell.csv"), index=False)
print(cal.groupby(["protocol", "model"])[["brier", "ece"]].mean().round(3).to_string())
'''),
    code('''
cf = calib.conformal(data); cf.to_csv(os.path.join(P["tables"], "conformal_coverage.csv"), index=False)
print(cf.groupby("protocol")[["coverage", "mean_set_size", "target_coverage"]].mean().round(3).to_string() if len(cf) else "no S2/S3/S4 splits available")
assert cal["brier"].between(0, 1).all()
PL.write_stage("09", True, notes=["conformal refits LR_L2; not computed from prediction files"], config={"alpha": cfg.ALPHA})
'''),
])

# ============================================================================ 10
add("10_gap_analysis.ipynb", [
    header("10", "Generalization gaps, bootstrap CIs, summary model (plan B08)",
           "gap = metric(S0) - metric(shifted protocol) per species x drug x model, with cluster-bootstrap CIs (clusters at 0.99 resampled, same resample for S0 and the shifted key), "
           "a mixed-effects summary (random intercept per species x drug cell; OLS fallback if statsmodels is missing) and a ranking of cells by mean gap.",
           [CODE_DS, "Outputs of 06, 07, 08."], "none", "Accelerator: None. Internet: Off.", "Minutes (bootstrap scales with BOOTSTRAP_B x cells).",
           ["tables/metrics_by_cell_model_protocol.csv", "tables/gap_table.csv", "tables/gap_bootstrap_ci.csv", "tables/mixed_effects_summary.csv", "tables/cell_ranking_by_gap.csv"],
           "Check the `engine` column of mixed_effects_summary.csv. Interpret rankings only where the bootstrap interval excludes zero. Mutation-driven drugs (e.g. fluoroquinolones) are a documented case: report them separately from pooled means.",
           "Re-run.", "11 and 12."),
    md("## 0. Bootstrap"), code(BOOT), code(RESTORE),
    code('''
import runner as R, rstats as RS, pandas as pd
CI_MODELS = ["LR_L2", "RF"]
Pr = RS.add_keys(R.collect_preds(P["preds"])); cl = PL.load_shards("clusters_v1").set_index("genome_id")
M_ = RS.seed_mean(RS.metric_table(Pr)); G = RS.gap_table(M_)
M_.to_csv(os.path.join(P["tables"], "metrics_by_cell_model_protocol.csv"), index=False); G.to_csv(os.path.join(P["tables"], "gap_table.csv"), index=False)
ci = pd.concat([RS.bootstrap_gap_ci(Pr, cl, m) for m in CI_MODELS if m in set(Pr.model)], ignore_index=True)
ci.to_csv(os.path.join(P["tables"], "gap_bootstrap_ci.csv"), index=False)
S = RS.summary_model(M_); S.to_csv(os.path.join(P["tables"], "mixed_effects_summary.csv"), index=False)
rank = RS.rank_cells(G); rank.to_csv(os.path.join(P["tables"], "cell_ranking_by_gap.csv"))
print(rank.round(3).to_string()); print(S.round(4).to_string())
print(M_.pivot_table(index="key", columns="model", values="balanced_accuracy").round(3).to_string())
PL.write_stage("10", True, notes=[S["engine"].iloc[0]], config={"ci_models": CI_MODELS, "B": cfg.BOOTSTRAP_B})
'''),
])

# ============================================================================ 11
add("11_shortcut_and_label_drift.ipynb", [
    header("11", "Shortcut analysis and label drift (plan B09)",
           "Shortcut: RF refit on one representative split per protocol; permutation-importance share on genes annotated for the drug / class versus other genes; Spearman correlation of scores with a leave-one-out lineage proxy; AUROC of the proxy alone. "
           "Label drift: prevalence and rule-based balanced accuracy stratified by laboratory method and testing-standard year, plus prevalence by collection year.",
           [CODE_DS, "Outputs of 06, 07, 08."], "none", "Accelerator: None. Internet: Off.", "Minutes to an hour (estimate).",
           ["tables/shortcut_analysis.csv", "tables/label_drift_strata.csv", "tables/prevalence_by_year.csv"],
           "importance_share_determinants is only meaningful where has_annotated_determinant is True. A temporal gap that coincides with a testing-standard change is label drift, not model drift; the strata table shows whether that confound is present.",
           "Re-run.", "12."),
    md("## 0. Bootstrap"), code(BOOT), code(RESTORE),
    code('''
import runner as R, rstats as RS, shortcut
SPECIES = None
data = R.Data(); Pr = RS.add_keys(R.collect_preds(P["preds"]))
S = shortcut.shortcut(data, SPECIES); S.to_csv(os.path.join(P["tables"], "shortcut_analysis.csv"), index=False)
if len(S): print(S.groupby("protocol")[["importance_share_determinants", "score_vs_lineage_proxy_spearman", "rf_auroc", "proxy_auroc"]].mean().round(3).to_string())
LD, byyr = shortcut.label_drift(data, Pr); LD.to_csv(os.path.join(P["tables"], "label_drift_strata.csv"), index=False); byyr.to_csv(os.path.join(P["tables"], "prevalence_by_year.csv"), index=False)
print(LD.head(12).to_string())
PL.write_stage("11", True, notes=["permutation importance, 3 representative splits per cell"], config={"perm_repeats": cfg.PERM_REPEATS})
'''),
])

# ============================================================================ 12
add("12_final_analysis.ipynb", [
    header("12", "Final analysis from stored predictions only (plan B10)",
           "Recomputes EVERY metric from the stored per-isolate predictions (nothing is read from notebook 10 except as a cross-check), checks that every prediction row belongs to a frozen test fold, "
           "and writes the final tables, the gap heatmap, performance-vs-protocol, reliability and prevalence-drift figures, and the VME / ME table.",
           [CODE_DS, "Outputs of 06, 07, 08, 09, 10, 11."], "none", "Accelerator: None. Internet: Off.", "Minutes.",
           ["tables/final_metrics.csv", "tables/final_gap_table.csv", "tables/final_vme_me_table.csv", "tables/final_performance_vs_protocol.csv",
            "figures/gap_heatmap.png", "figures/performance_vs_protocol.png", "figures/calibration_reliability.png", "figures/prevalence_drift.png", "paper/RESULTS_FROM_PREDICTIONS.md"],
           "The cross-check against notebook 10 must agree to 1e-9. Open every figure before you cite it.", "Re-run.", "Write the paper from paper/RESULTS_FROM_PREDICTIONS.md and the tables; every number must trace to a prediction file."),
    md("## 0. Bootstrap"), code(BOOT), code(RESTORE),
    code('''
import numpy as np, pandas as pd, runner as R, rstats as RS, figs
print("frozen artifacts verified:", PL.verify_frozen())
Pr = RS.add_keys(R.collect_preds(P["preds"]))
sp_df = PL.load_table("splits_v1", "splits")
chk = Pr[["species", "drug", "protocol", "split_id", "genome_id"]].drop_duplicates().merge(
    sp_df[sp_df.role == "test"], on=["species", "drug", "protocol", "split_id", "genome_id"], how="left", indicator=True)
assert (chk["_merge"] == "both").all(), "prediction rows outside the frozen test folds"
M_ = RS.seed_mean(RS.metric_table(Pr)); G = RS.gap_table(M_)
M_.to_csv(os.path.join(P["tables"], "final_metrics.csv"), index=False); G.to_csv(os.path.join(P["tables"], "final_gap_table.csv"), index=False)
prev = os.path.join(P["tables"], "metrics_by_cell_model_protocol.csv")
if os.path.exists(prev):
    j = M_.merge(pd.read_csv(prev), on=RS.CELL + ["model", "key"], suffixes=("", "_10"))
    assert len(j) and np.nanmax(np.abs(j["balanced_accuracy"] - j["balanced_accuracy_10"])) < 1e-9, "notebook 10 and 12 disagree"
    print("cross-check against notebook 10 OK on", len(j), "rows")
E = M_.groupby(["model", "key"], as_index=False)[["vme", "me", "sensitivity", "specificity"]].mean(); E.to_csv(os.path.join(P["tables"], "final_vme_me_table.csv"), index=False)
'''),
    code('''
ml = [m for m in M_.model.unique() if not m.startswith(("R0", "K0"))]
figs.gap_heatmap(G, ml, os.path.join(P["figures"], "gap_heatmap.png"))
piv = figs.performance_vs_protocol(M_, os.path.join(P["figures"], "performance_vs_protocol.png")); piv.round(4).to_csv(os.path.join(P["tables"], "final_performance_vs_protocol.csv"))
if ml: figs.reliability(Pr, M_[M_.model.isin(ml)].groupby("model")["auroc"].mean().idxmax(), os.path.join(P["figures"], "calibration_reliability.png"))
L = PL.load_shards("labels_v1")
if L["year"].notna().any(): figs.prevalence_drift(L, os.path.join(P["figures"], "prevalence_drift.png"))
with open(os.path.join(P["paper"], "RESULTS_FROM_PREDICTIONS.md"), "w") as f:
    f.write("# Results recomputed from stored predictions\\n\\nSMOKE=" + str(cfg.SMOKE) + " (True means SYNTHETIC data: not a result)\\n\\n## Mean balanced accuracy by protocol key and model\\n\\n```\\n" + piv.round(3).to_string() + "\\n```\\n\\n## VME / ME (mean over cells)\\n\\n```\\n" + E.round(3).to_string() + "\\n```\\n")
print(piv.round(3).to_string())
verify_outputs([os.path.join(P["tables"], "final_metrics.csv"), os.path.join(P["tables"], "final_gap_table.csv"), os.path.join(P["tables"], "final_vme_me_table.csv")])
assert len(M_) > 0 and M_["balanced_accuracy"].between(0, 1).all()
PL.write_stage("12", True, notes=["metrics recomputed from predictions only"], config={"n_prediction_rows": int(len(Pr))})
'''),
])


# ============================================================================ 13-16: feature set v2 (added after notebook 10 showed v1 annotation artefacts)
add("13_features_v2_acquired_determinants.ipynb", [
    header("13", "Feature set v2: canonical acquired determinants + annotation-batch probe (amendment 02)",
           "Notebook 10 showed the v1 gene columns are dominated by annotation artefacts (one gene under several names, chromosomal housekeeping genes in 60-90% of genomes, K-12 accession ids in ~25% of E. coli genomes) and the rule baseline R0 was degenerate. "
           "This notebook maps every v1 column to ONE canonical acquired-resistance family (features_v2.py, fixed rules, written before any v2 result), writes features_v2__<species>, and runs a probe: how well do the discarded columns predict the isolation year?",
           [CODE_DS, "Output of notebook 06 (frozen data and splits)."], "none", "Accelerator: None. Internet: Off.", "Minutes.",
           ["data/features_v2__<species>.parquet", "audit/feature_v2_audit.json", "tables/batch_probe_year_auroc.csv"],
           "Read audit/feature_v2_audit.json: families kept per species, genomes with no family (they are genomes with no acquired determinant, a legitimate state), and the probe table. "
           "A probe AUROC clearly above 0.5 for the discarded columns is the evidence that v1 features carry annotation era.",
           "Re-run (deterministic).", "14 (baselines v2) and 15 (ML v2)."),
    md("## 0. Bootstrap"), code(BOOT), code(RESTORE),
    code('''
import features_v2 as FV, pandas as pd, json
print("frozen artifacts verified:", PL.verify_frozen())
aud = FV.build_features_v2()
for sp, a in aud.items():
    print(sp, {k: v for k, v in a.items() if k != "families_kept"}); print("   families:", a["families_kept"])
pr = FV.batch_probe(); pr.to_csv(os.path.join(P["tables"], "batch_probe_year_auroc.csv"), index=False)
print(pr.round(3).to_string())
new, total = PL.freeze(); print("frozen artifacts recorded:", new, "new,", total, "total"); print("verify:", PL.verify_frozen(), "files OK")
PL.write_stage("13", True, notes=["feature set v2 written", "batch probe"], config={"n_family_rules": len(FV.FAMILIES)})
'''),
])

add("14_baselines_v2.ipynb", [
    header("14", "Baselines on feature set v2: rule baseline R0_rules and lineage priors",
           "R0_rules: Resistant if any acquired determinant that the fixed rule table (features_v2.R0_RULES) lists for the drug is present. K0_cluster and K0_nn as in notebook 07, but on v2 features. Predictions go to results/preds_v2.",
           [CODE_DS, "Outputs of 06 and 13."], "none", "Accelerator: None. Internet: Off.", "Minutes.", ["results/preds_v2/<species>__<drug>__<model>__s<seed>.npz"],
           "The printout lists (species, drug) cells where the rule table has NO family present in the data: R0_rules then predicts all Susceptible (expected for fluoroquinolones: chromosomal mutations are invisible to presence features).",
           "Re-run: finished jobs are skipped.", "15."),
    md("## 0. Bootstrap"), code(BOOT), code(RESTORE),
    code('''
import runner as R, features_v2 as FV
data = R.Data(feature_set="v2"); SPECIES = None
print("frozen artifacts verified:", PL.verify_frozen())
nofam = []
for sp, d in data.cells(SPECIES):
    _, _F = data.cell(sp, d)
    if not [f for f in FV.r0_families(d) if f in set(_F.columns[_F.values.sum(0) > 0])]:
        nofam.append((sp, d))
print("cells with NO rule family present (R0_rules predicts all S):", nofam)
with REG.run("14_baselines_v2", kind="baselines"):
    n = R.run_grid(data, P["preds_v2"], kinds=R.BASE_KINDS_V2, species=SPECIES, time_budget_h=cfg.TIME_BUDGET_H)
todo = R.pending_jobs(data, P["preds_v2"], R.BASE_KINDS_V2, SPECIES)
print("jobs run:", n, "| JOBS STILL PENDING:", len(todo), "-> COMPLETE" if not todo else "-> NOT COMPLETE: run again")
PL.write_stage("14", not todo, notes=[f"jobs={n}", f"pending={len(todo)}", f"cells without rule family: {nofam}"], config={"kinds": R.BASE_KINDS_V2})
'''),
])

add("15_ml_models_v2.ipynb", [
    header("15", "ML models on feature set v2",
           "Same learners, seeds and frozen splits as notebook 08, on the canonical acquired-determinant features (about 25-50 columns instead of 550-2300), so it is much faster. Predictions go to results/preds_v2.",
           [CODE_DS, "Outputs of 06 and 13."], "none", "Accelerator: None (CPU). Internet: Off.",
           "Likely 1-3 hours in total (few columns); stops after TIME_BUDGET_H, re-run until 0 pending. Can be split with SPECIES / MODELS across accounts.",
           ["results/preds_v2/<species>__<drug>__<model>__s<seed>.npz"], "JOBS STILL PENDING must be 0.", "Re-run: finished jobs are skipped.", "16."),
    md("## 0. Bootstrap"), code(BOOT), code(RESTORE),
    code('''
import runner as R, models as M
SPECIES, MODELS, DRUGS = None, None, None
avail = M.available_ml(); kinds = MODELS or avail
print("frozen artifacts verified:", PL.verify_frozen(), "| learners:", kinds)
data = R.Data(feature_set="v2")
with REG.run("15_ml_models_v2", kind="ml"):
    n = R.run_grid(data, P["preds_v2"], kinds=kinds, species=SPECIES, drugs=DRUGS, time_budget_h=cfg.TIME_BUDGET_H)
todo = R.pending_jobs(data, P["preds_v2"], kinds, SPECIES, DRUGS)
print("jobs run:", n, "| JOBS STILL PENDING:", len(todo), "-> COMPLETE" if not todo else "-> NOT COMPLETE: run again (attach this output + 06 + 13)")
PL.write_stage("15", not todo, notes=[f"jobs={n}", f"pending={len(todo)}", f"models={kinds}"], config={"kinds": kinds})
'''),
])

add("16_gap_analysis_v2.ipynb", [
    header("16", "Gap analysis on feature set v2 and v1-versus-v2 comparison",
           "Notebook 10's analysis on results/preds_v2 (tables carry the suffix _v2), plus a paired comparison v1 vs v2: for each (cell, model, protocol key) the balanced accuracy under each feature set and the difference. This is the artefact-inflation result.",
           [CODE_DS, "Outputs of 06, 07, 08 (v1), 13, 14, 15 (v2)."], "none", "Accelerator: None. Internet: Off.", "About 10-15 minutes (bootstrap).",
           ["tables/metrics_by_cell_model_protocol_v2.csv", "tables/gap_table_v2.csv", "tables/gap_bootstrap_ci_v2.csv", "tables/mixed_effects_summary_v2.csv", "tables/cell_ranking_by_gap_v2.csv", "tables/v1_vs_v2_paired.csv"],
           "Interpret gaps only where the bootstrap interval excludes zero. Report fluoroquinolones separately (chromosomal mutations).", "Re-run.", "Send me the tables."),
    md("## 0. Bootstrap"), code(BOOT), code(RESTORE),
    code('''
import runner as R, rstats as RS, pandas as pd
CI_MODELS = ["LR_L2", "RF"]
Pr2 = RS.add_keys(R.collect_preds(P["preds_v2"])); cl = PL.load_shards("clusters_v1").set_index("genome_id")
M2 = RS.seed_mean(RS.metric_table(Pr2)); G2 = RS.gap_table(M2)
M2.to_csv(os.path.join(P["tables"], "metrics_by_cell_model_protocol_v2.csv"), index=False); G2.to_csv(os.path.join(P["tables"], "gap_table_v2.csv"), index=False)
ci = pd.concat([RS.bootstrap_gap_ci(Pr2, cl, m) for m in CI_MODELS if m in set(Pr2.model)], ignore_index=True); ci.to_csv(os.path.join(P["tables"], "gap_bootstrap_ci_v2.csv"), index=False)
S = RS.summary_model(M2); S.to_csv(os.path.join(P["tables"], "mixed_effects_summary_v2.csv"), index=False)
rank = RS.rank_cells(G2); rank.to_csv(os.path.join(P["tables"], "cell_ranking_by_gap_v2.csv"))
print(rank.round(3).to_string()); print(S.round(4).to_string())
print(M2.pivot_table(index="key", columns="model", values="balanced_accuracy").round(3).to_string())
'''),
    code('''
Pr1 = RS.add_keys(R.collect_preds(P["preds"], kinds=sorted(set(Pr2.model) - {"R0_rules"})))
M1 = RS.seed_mean(RS.metric_table(Pr1))
keys = ["species", "drug", "model", "key"]
J = M1[keys + ["balanced_accuracy", "auroc"]].merge(M2[keys + ["balanced_accuracy", "auroc"]], on=keys, suffixes=("_v1", "_v2"))
J["ba_diff_v2_minus_v1"] = J.balanced_accuracy_v2 - J.balanced_accuracy_v1
J.to_csv(os.path.join(P["tables"], "v1_vs_v2_paired.csv"), index=False)
print(J.groupby(["model", "key"])[["balanced_accuracy_v1", "balanced_accuracy_v2", "ba_diff_v2_minus_v1"]].mean().round(3).to_string())
PL.write_stage("16", True, notes=[S["engine"].iloc[0]], config={"ci_models": CI_MODELS, "B": cfg.BOOTSTRAP_B})
'''),
])



add("17_external_source_probe.ipynb", [
    header("17", "Probe candidate external sources (amendment 02): what can actually be downloaded and in which schema",
           "Nothing is trained here. The notebook asks each candidate source for its landing page / listing and prints status, size and the first lines, so the adapters (genotype names -> features_v2 families, phenotype -> S/R, dedup against BV-BRC) are written against the real schema, not a guess. "
           "Candidates: EMBL-EBI AMR Portal / CABBAGE (nine sources, AMRFinderPlus genotypes), NCBI Pathogen Detection metadata (AST), Liverpool E. coli set (762 isolates, CC BY 4.0).",
           [CODE_DS], "none", "Accelerator: None. **Internet: ON.**", "Under 5 minutes.", ["audit/external_probe.json"],
           "Send me the printed output and audit/external_probe.json. A source is usable only if (a) the genotype table can be mapped to features_v2 families, (b) phenotypes are S/R per isolate-drug, (c) isolates can be deduplicated against BV-BRC by BioSample or assembly accession.",
           "Re-run; a URL that fails is reported, not fatal.", "I write the adapters and the cross-dataset / external-validation notebooks."),
    md("## 0. Bootstrap"), code(BOOT),
    code('''
import requests, json
CANDIDATES = [
    "https://www.ebi.ac.uk/amr",
    "https://ftp.ebi.ac.uk/pub/databases/amr_portal/",
    "https://ftp.ebi.ac.uk/pub/databases/amr_portal/releases/",
    "https://ftp.ncbi.nlm.nih.gov/pathogen/Results/Escherichia_Shigella/",
    "https://ftp.ncbi.nlm.nih.gov/pathogen/Results/Salmonella/",
    "https://ftp.ncbi.nlm.nih.gov/pathogen/Results/Klebsiella/",
    "https://ftp.ncbi.nlm.nih.gov/pathogen/Results/Staphylococcus_aureus/",
    "https://datacat.liverpool.ac.uk/3008/",
    "https://datacat.liverpool.ac.uk/3008/1/README.md",
    "https://zenodo.org/records/12692732",
]
out = {}
for u in CANDIDATES:
    try:
        r = requests.get(u, timeout=40, headers={"User-Agent": "amrshift-probe"})
        out[u] = {"status": r.status_code, "content_type": r.headers.get("content-type"), "bytes": len(r.content), "head": r.text[:1500]}
    except Exception as e:
        out[u] = {"error": repr(e)[:300]}
    print("\\n==", u, "->", out[u].get("status", out[u].get("error")), out[u].get("content_type"), out[u].get("bytes"))
    print((out[u].get("head") or "")[:800])
write_json(os.path.join(cfg.ROOT, "audit", "external_probe.json"), out) if os.path.isdir(os.path.join(cfg.ROOT, "audit")) else None
PL.write_stage("17", True, notes=["external sources probed"], config={"n_urls": len(CANDIDATES)})
'''),
], internet=True)



# ============================================================================ 18-21: extension analyses on feature set v2
add("18_time_diagnostics_v2.ipynb", [
    header("18", "Per-fold S2/S3/S4 report and drift diagnostics (amendment 02)",
           "(a) Per-fold balanced accuracy and AUROC for S2, S3, S4 (a pooled AUROC below 0.5, as seen for S. aureus cefoxitin on v1, can hide fold-level sign flips). "
           "(b) For each S2 origin: label drift, population stability index of the acquired-determinant families, and three AUROCs (forward, in-distribution, oracle inside the test period). These are diagnostics, not a formal decomposition.",
           [CODE_DS, "Outputs of 06, 13, 14, 15."], "none", "Accelerator: None. Internet: Off.", "Minutes.",
           ["tables/fold_report_v2.csv", "tables/s2_drift_diagnostics_v2.csv", "tables/s2_drift_summary_v2.csv"],
           "Read s2_drift_summary_v2.csv: when gap_vs_oracle is large and PSI small, the future is learnable but the past rule changed (concept drift); when PSI is large and gap_vs_oracle small, the genotype mix changed (covariate drift).",
           "Re-run.", "19."),
    md("## 0. Bootstrap"), code(BOOT), code(RESTORE),
    code('''
import runner as R, extras as X, pandas as pd
Pr = R.collect_preds(P["preds_v2"])
fr = X.fold_report(Pr); fr.to_csv(os.path.join(P["tables"], "fold_report_v2.csv"), index=False)
print("folds with AUROC < 0.5:", int(fr.auroc_below_chance.sum()), "of", len(fr)); print(fr[fr.auroc_below_chance].head(20).to_string())
data = R.Data(feature_set="v2")
dd = X.drift_diagnostics(data, "S2"); dd.to_csv(os.path.join(P["tables"], "s2_drift_diagnostics_v2.csv"), index=False)
sm = dd.groupby(["species", "drug"], as_index=False)[["label_drift", "psi_mean", "psi_max", "auc_forward", "auc_in_dist", "auc_oracle", "gap_vs_in_dist", "gap_vs_oracle"]].mean()
sm.to_csv(os.path.join(P["tables"], "s2_drift_summary_v2.csv"), index=False); print(sm.round(3).to_string())
PL.write_stage("18", True, notes=["per-fold report", "S2 drift diagnostics"], config={})
'''),
])

add("19_mcnemar_and_ensemble_v2.ipynb", [
    header("19", "McNemar model comparison (Holm) and a mean-probability ensemble (amendment 02)",
           "Computed from stored predictions only. McNemar: exact test on correctness for the same test rows, model pairs LR_L2/RF, LR_L2/XGB, XGB/RF, LR_L2/K0_cluster; Holm correction over all tests; SECONDARY because errors are correlated within lineage. "
           "Ensemble: mean of LR_L2, XGB and RF probabilities, reported as one more model (a negative result is a result).",
           [CODE_DS, "Outputs of 06, 14, 15."], "none", "Accelerator: None. Internet: Off.", "Minutes.",
           ["tables/mcnemar_v2.csv", "tables/mcnemar_summary_v2.csv", "tables/ensemble_vs_members_v2.csv"],
           "Interpret McNemar only as supporting evidence; the primary comparison is the bootstrap CI in 16.", "Re-run.", "20."),
    md("## 0. Bootstrap"), code(BOOT), code(RESTORE),
    code('''
import runner as R, extras as X, rstats as RS, pandas as pd
Pr = R.collect_preds(P["preds_v2"])
mc = X.mcnemar_table(Pr); mc.to_csv(os.path.join(P["tables"], "mcnemar_v2.csv"), index=False)
sm = mc.groupby(["key", "model_a", "model_b"]).agg(tests=("p", "size"), significant_holm=("significant_holm_0.05", "sum"), mean_acc_a=("acc_a", "mean"), mean_acc_b=("acc_b", "mean")).reset_index()
sm.to_csv(os.path.join(P["tables"], "mcnemar_summary_v2.csv"), index=False); print(sm.round(3).to_string())
E_ = X.ensemble_preds(Pr)
both = pd.concat([Pr[Pr.model.isin(["LR_L2", "XGB", "RF"])], E_[Pr.columns.intersection(E_.columns)]], ignore_index=True)
Mx = RS.seed_mean(RS.metric_table(RS.add_keys(both)))
cmp_ = Mx.pivot_table(index="key", columns="model", values="balanced_accuracy"); cmp_.to_csv(os.path.join(P["tables"], "ensemble_vs_members_v2.csv")); print(cmp_.round(3).to_string())
PL.write_stage("19", True, notes=["mcnemar", "ensemble"], config={})
'''),
])

add("20_ablations_v2.ipynb", [
    header("20", "Ablations on logistic regression (amendment 02)",
           "Variants on the frozen splits: genes (reference), genes+cluster id, cluster id only, C=0.01, C=100, no class weighting, L1. "
           "Shows how much of the performance is lineage identity, and how sensitive the gaps are to regularisation and class weighting.",
           [CODE_DS, "Outputs of 06 and 13."], "none", "Accelerator: None. Internet: Off.", "Tens of minutes to about an hour (7 variants x all protocols x 24 cells, few features).",
           ["tables/ablation_v2.csv", "tables/ablation_summary_v2.csv"], "Compare each variant with `genes` per protocol key: a variant that matches `genes` at S0 but not at S2/S3 shows where the signal is shifted.",
           "Re-run.", "21."),
    md("## 0. Bootstrap"), code(BOOT), code(RESTORE),
    code('''
import runner as R, extras as X
data = R.Data(feature_set="v2")
with REG.run("20_ablations_v2", kind="ablation"):
    ab = X.ablation(data)
ab.to_csv(os.path.join(P["tables"], "ablation_v2.csv"), index=False)
sm = ab.pivot_table(index="variant", columns="key", values="balanced_accuracy", aggfunc="mean"); sm.to_csv(os.path.join(P["tables"], "ablation_summary_v2.csv")); print(sm.round(3).to_string())
PL.write_stage("20", True, notes=["ablations"], config={})
'''),
])

add("21_explanation_fidelity_v2.ipynb", [
    header("21", "Explanation fidelity against known determinants (amendment 02)",
           "For every cell, the top-3 families by LR |coefficient| and RF importance are compared with the families that the fixed rule table lists for the drug. precision@3 and recall are reported; cells with no expected family present are NaN. "
           "This tests whether the models rely on the biology (for example mecA for cefoxitin) or on shortcuts.",
           [CODE_DS, "Outputs of 06 and 13."], "none", "Accelerator: None. Internet: Off.", "Minutes.",
           ["tables/explanation_fidelity_v2.csv", "tables/explanation_fidelity_summary_v2.csv"],
           "Low precision in cells where good accuracy was reported = the model uses non-causal correlates (co-carriage on plasmids is a legitimate caveat: report it).", "Re-run.", "Send me the tables."),
    md("## 0. Bootstrap"), code(BOOT), code(RESTORE),
    code('''
import runner as R, extras as X
data = R.Data(feature_set="v2")
ef = X.explanation_fidelity(data); ef.to_csv(os.path.join(P["tables"], "explanation_fidelity_v2.csv"), index=False)
sm = ef.groupby("model")[["precision_at_k", "precision_attainable", "top1_expected", "recall_expected"]].mean(); sm.to_csv(os.path.join(P["tables"], "explanation_fidelity_summary_v2.csv")); print(sm.round(3).to_string())
print(ef[["species", "drug", "model", "top_k", "expected_present", "precision_attainable", "top1_expected"]].to_string())
PL.write_stage("21", True, notes=["explanation fidelity"], config={})
'''),
])



add("22_calibration_conformal_v2.ipynb", [
    header("22", "Calibration and conformal coverage on feature set v2 (repeat of notebook 09)",
           "Notebook 09 on v1 features found split-conformal coverage of only 0.71-0.79 under S2/S3/S4 (target 0.90) and ECE rising from 0.04 (S0) to about 0.14 (S2). This repeats both on the cleaned features, so the paper can say whether miscalibration under shift survives the artefact removal.",
           [CODE_DS, "Outputs of 06, 13, 14, 15."], "none", "Accelerator: None. Internet: Off.", "About 10 minutes.",
           ["tables/calibration_by_cell_v2.csv", "tables/conformal_coverage_v2.csv"], "Compare mean coverage in S2/S3/S4 with the target; compare ECE per protocol with notebook 09. R0_rules rows are a rule (0/1 scores), so their Brier/ECE are not comparable.", "Re-run.", "Send me the printout."),
    md("## 0. Bootstrap"), code(BOOT), code(RESTORE),
    code('''
import runner as R, rstats as RS, calib, pandas as pd
print("frozen artifacts verified:", PL.verify_frozen())
data = R.Data(feature_set="v2"); Pr = RS.add_keys(R.collect_preds(P["preds_v2"])); print(len(Pr), "prediction rows;", sorted(Pr.model.unique()))
cal = calib.calibration_table(Pr); cal.to_csv(os.path.join(P["tables"], "calibration_by_cell_v2.csv"), index=False)
print(cal.groupby(["protocol", "model"])[["brier", "ece"]].mean().round(3).to_string())
cf = calib.conformal(data); cf.to_csv(os.path.join(P["tables"], "conformal_coverage_v2.csv"), index=False)
print(cf.groupby("protocol")[["coverage", "mean_set_size", "target_coverage"]].mean().round(3).to_string() if len(cf) else "no S2/S3/S4 splits available")
assert cal["brier"].between(0, 1).all()
PL.write_stage("22", True, notes=["conformal refits LR_L2 on v2"], config={"alpha": cfg.ALPHA})
'''),
])



add("17b_external_probe_deep.ipynb", [
    header("17b", "Deeper probe of external sources and of BV-BRC identifier fields (amendment 02)",
           "17 showed that the EBI AMR Portal FTP, NCBI Pathogen FTP and the Liverpool record are reachable. This probe prints (a) the full EBI README and the file listing of the newest release, (b) the NCBI Pathogen folder names and the newest release folders for the four species, (c) the file links on the Liverpool record page, (d) which identifier fields BV-BRC genome records carry (biosample, bioproject, assembly accessions) and how often they are filled. (d) decides whether deduplication against BV-BRC and leave-one-BioProject-out are possible.",
           [CODE_DS], "none", "Accelerator: None. **Internet: ON.**", "Under 5 minutes.", ["audit/external_probe_deep.json"],
           "Send me the printed output and the json.", "Re-run; failures are reported, not fatal.", "I write the adapters."),
    md("## 0. Bootstrap"), code(BOOT),
    code('''
import requests, re, json, bvbrc
H = {"User-Agent": "amrshift-probe"}
def get(u, n=60000):
    try:
        r = requests.get(u, timeout=60, headers=H); return r.status_code, r.text[:n]
    except Exception as e:
        return 0, "ERROR " + repr(e)[:300]
def links(html):
    return [h for h in re.findall(r'href="([^"?#]+)"', html) if not h.startswith(("/icons", "http://www.w3", "?"))]
out = {}
# (a) EBI
st, txt = get("https://ftp.ebi.ac.uk/pub/databases/amr_portal/README", 12000); out["ebi_readme"] = txt; print("== EBI README", st); print(txt[:6000])
st, txt = get("https://ftp.ebi.ac.uk/pub/databases/amr_portal/"); out["ebi_root_links"] = links(txt); print("\\n== EBI root links:", out["ebi_root_links"])
st, txt = get("https://ftp.ebi.ac.uk/pub/databases/amr_portal/releases/"); out["ebi_release_links"] = links(txt); print("== EBI releases:", out["ebi_release_links"])
for rel in [l for l in out["ebi_release_links"] if re.match(r"\\d{4}-\\d{2}/?$", l)][-1:]:
    st, txt = get("https://ftp.ebi.ac.uk/pub/databases/amr_portal/releases/" + rel)
    rows = re.findall(r'<a href="([^"]+)">[^<]+</a></td><td[^>]*>([^<]*)</td><td[^>]*>([^<]*)</td>', txt)
    out["ebi_latest_files"] = rows; print("== EBI", rel, st); [print("  ", r) for r in rows]
# (b) NCBI Pathogen
st, txt = get("https://ftp.ncbi.nlm.nih.gov/pathogen/Results/"); out["ncbi_results"] = links(txt); print("\\n== NCBI Results folders:", out["ncbi_results"])
for sp in ["Salmonella", "Klebsiella", "Staphylococcus_aureus"] + [l.strip("/") for l in out["ncbi_results"] if l.lower().startswith("escherichia")]:
    st, txt = get(f"https://ftp.ncbi.nlm.nih.gov/pathogen/Results/{sp}/"); L = [l for l in links(txt) if l.startswith("PDG")]
    out["ncbi_" + sp] = L[-4:]; print("== NCBI", sp, st, "newest:", L[-4:])
# (c) Liverpool
st, txt = get("https://datacat.liverpool.ac.uk/3008/"); out["liverpool_links"] = [l for l in links(txt) if re.search(r"\\.(csv|zip|tsv|xlsx|txt|md|gz)$", l, re.I)]; print("\\n== Liverpool file links:", out["liverpool_links"])
st, txt = get("https://datacat.liverpool.ac.uk/3008/1/README.md", 8000); out["liverpool_readme"] = txt; print(txt[:5000])
# (d) BV-BRC identifier fields
try:
    df = bvbrc.api_get("genome", "eq(taxon_id,562)", select=None, page=300, max_rows=300)
except Exception as e:
    import pandas as pd; df = pd.DataFrame(); print("BV-BRC genome query failed:", repr(e)[:300])
cand = [c for c in df.columns if re.search(r"bio|accession|sra|assembly|project|collection|isolation_country", c, re.I)]
cov = {c: round(float(df[c].astype(str).str.strip().replace({"nan": "", "None": "", "[]": ""}).ne("").mean()), 3) for c in cand}
out["bvbrc_genome_id_fields_coverage"] = cov; out["bvbrc_genome_all_fields"] = list(df.columns)
print("\\n== BV-BRC genome fields mentioning bio/accession/sra/assembly/project (share filled, 300 E. coli genomes):"); [print("  ", k, v) for k, v in cov.items()]
write_json(os.path.join(cfg.ROOT, "audit", "external_probe_deep.json"), out) if os.path.isdir(os.path.join(cfg.ROOT, "audit")) else None
PL.write_stage("17b", True, notes=["deep probe"], config={})
'''),
], internet=True)


add("17c_external_schema_peek.ipynb", [
    header("17c", "Schema peek of the external datasets (amendment 03)",
           "Downloads the EBI AMR Portal phenotype/genotype/merged parquet files (about 40 MB), the Liverpool E. coli tables and annotations, and peeks at the NCBI Pathogen metadata header. Prints every column with dtype, fill rate and example or top values, so the loaders in notebook 23 can be checked against the REAL schema. Nothing is trained or evaluated.",
           [CODE_DS], "none", "Accelerator: None. **Internet: ON.**", "5-10 minutes (downloads).", ["audit/external_schema.json", "audit/external_schema_printout.txt"],
           "Send me the printed output (or the txt) and the json. Look at the lines that start with 'COLUMNS' first.", "Re-run; each download is independent and failures are reported, not fatal.", "Notebook 23 (load, harmonise, audit overlap)."),
    md("## 0. Bootstrap"), code(BOOT),
    code('''
import requests, re, json, io, zipfile, pandas as pd
import external as X
H = {"User-Agent": "amrshift-probe"}
EXT = os.path.join(cfg.WORK_DIR if hasattr(cfg, "WORK_DIR") else "/kaggle/working", "ext_downloads"); os.makedirs(EXT, exist_ok=True)
LOG = []
def say(*a):
    s = " ".join(str(x) for x in a); print(s); LOG.append(s)
def dl(url, name, timeout=900):
    path = os.path.join(EXT, name)
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return path
    try:
        with requests.get(url, stream=True, timeout=timeout, headers=H) as r:
            r.raise_for_status()
            with open(path, "wb") as f:
                for ch in r.iter_content(1 << 20):
                    f.write(ch)
        return path
    except Exception as e:
        say("DOWNLOAD FAILED", url, repr(e)[:200]); return None
def links(html):
    return [h for h in re.findall(r'href="([^"?#]+)"', html) if not h.startswith(("/icons", "http://www.w3", "?"))]
def get_text(u, n=200000, rng=None):
    try:
        h = dict(H); 
        if rng: h["Range"] = rng
        r = requests.get(u, timeout=120, headers=h); return r.status_code, r.text[:n]
    except Exception as e:
        return 0, "ERROR " + repr(e)[:200]
def show(df, name):
    rep = X.schema_report(df, name); SCH[name] = rep
    say(f"\\nCOLUMNS of {name}: rows={rep['rows']}")
    for c, i in rep["columns"].items():
        say("  ", c, "|", i["dtype"], "| filled", i["filled"], "| nunique", i.get("nunique"), "|", i.get("top") or i.get("examples"))
    say("HEAD:"); say(df.head(3).T.to_string()[:2500])
SCH = {}
'''),
    md("## 1. EBI AMR Portal (newest release)"),
    code('''
BASE = "https://ftp.ebi.ac.uk/pub/databases/amr_portal/releases/"
st, txt = get_text(BASE); rels = [l.strip("/") for l in links(txt) if re.match(r"\\d{4}-\\d{2}/?$", l)]
REL = sorted(rels)[-1] if rels else "2026-07"; say("EBI release used:", REL, "| all:", rels)
st, y = get_text(BASE + "releases.yml") if False else get_text("https://ftp.ebi.ac.uk/pub/databases/amr_portal/releases/releases.yml", 4000); say("releases.yml:", y[:1500])
for fn in ["manifest.yaml", "md5sums"]:
    st, t = get_text(f"{BASE}{REL}/{fn}", 6000); say(f"== {fn} ({st})"); say(t[:2500])
EBI = {}
for fn in ["phenotype.parquet", "genotype.parquet", "phenotype_genotype_merged.parquet"]:
    pth = dl(f"{BASE}{REL}/{fn}", f"ebi_{REL}_{fn}")
    if pth:
        try:
            EBI[fn] = pd.read_parquet(pth); show(EBI[fn], "EBI " + fn)
        except Exception as e:
            say("READ FAILED", fn, repr(e)[:300])
SEL = {}
if "phenotype.parquet" in EBI:
    ph = EBI["phenotype.parquet"]; cp = X.detect(ph, X.PH_PAT); say("\\nDETECTED phenotype columns:", cp)
    sp = ph[cp["species"]].map(X.norm_species) if cp["species"] else None
    if sp is not None:
        say("rows per benchmark species:", sp.value_counts(dropna=False).head(8).to_dict())
    if cp["source"]:
        say("rows per source:", ph[cp["source"]].astype(str).value_counts().head(15).to_dict())
if "genotype.parquet" in EBI:
    say("DETECTED genotype columns:", X.detect(EBI["genotype.parquet"], X.GT_PAT))
'''),
    md("## 2. Liverpool E. coli (762 isolates)"),
    code('''
LP = "https://datacat.liverpool.ac.uk/3008/"
tidy = dl(LP + "2/meta_data_tidy.txt", "liverpool_meta_data_tidy.txt"); ann = dl(LP + "3/annots.zip", "liverpool_annots.zip")
if tidy:
    t = pd.read_csv(tidy, sep=None, engine="python"); show(t, "Liverpool meta_data_tidy")
    say("disk_* columns:", [c for c in t.columns if str(c).startswith("disk_")]); say("mic_* columns:", [c for c in t.columns if str(c).startswith("mic_")][:30])
if ann:
    with zipfile.ZipFile(ann) as z:
        nm = [n for n in z.namelist() if not n.endswith("/")]; say("annots.zip members:", len(nm), nm[:5])
        if nm:
            a = pd.read_csv(io.BytesIO(z.read(nm[0])), sep="\\t"); show(a, "Liverpool annots first file " + nm[0])
'''),
    md("## 3. NCBI Pathogen Detection (metadata header only)"),
    code('''
NB_ = "https://ftp.ncbi.nlm.nih.gov/pathogen/Results/Escherichia_coli_Shigella/"
st, t = get_text(NB_); L1 = links(t); say("NCBI E. coli folder entries:", [l for l in L1 if not l.startswith("PDG")][:20], "| newest PDG:", [l for l in L1 if l.startswith("PDG")][-3:])
for sub in ["latest_snps/", "latest_kmer/"]:
    st, t = get_text(NB_ + sub); L2 = links(t); say(f"== {sub} ({st}):", L2[:30])
st, t = get_text(NB_ + "latest_snps/Metadata/"); L3 = [l for l in links(t) if l.endswith(".tsv")]; say("Metadata files:", L3)
for f in L3[:1]:
    st, head = get_text(NB_ + "latest_snps/Metadata/" + f, 200000, rng="bytes=0-200000")
    first = head.splitlines()[:1]; cols = first[0].split("\\t") if first else []
    say("METADATA COLUMNS:", cols)
    rows = [r.split("\\t") for r in head.splitlines()[1:6]]
    for r in rows[:3]: say("  row:", dict(zip(cols, r)))
st, t = get_text("https://ftp.ncbi.nlm.nih.gov/pathogen/Antimicrobial_resistance/"); say("NCBI Antimicrobial_resistance folder:", links(t)[:30])
'''),
    code('''
write_json(os.path.join(cfg.ROOT, "audit", "external_schema.json"), SCH)
open(os.path.join(cfg.ROOT, "audit", "external_schema_printout.txt"), "w").write("\\n".join(LOG))
PL.write_stage("17c", True, notes=["schema peek"], config={"tables": list(SCH)})
'''),
], internet=True)


add("23_external_load_and_audit.ipynb", [
    header("23", "Load the external datasets, harmonise them to the v2 families, audit overlap with BV-BRC (amendment 03)",
           "Builds, for the EBI AMR Portal (CABBAGE) and the Liverpool E. coli set, a label table and a 0/1 table of the SAME v2 determinant families used for BV-BRC (AMRFinderPlus gene symbols mapped by `canonical_family`; point mutations excluded). Flags rows whose BioSample is already in the BV-BRC benchmark (they are NOT independent) and prints how many new, independent labelled isolates remain per cell, the label prevalence and year range, and which training families never occur externally. NO model is trained or scored here: the one-shot evaluation (notebook 24) is fixed in writing first.",
           [CODE_DS, "Outputs of 03 and 13 (labels and v2 features of BV-BRC) - the same ones used for 14/15."], "none (data are downloaded; CC BY 4.0 for both sources)", "Accelerator: None. **Internet: ON.**", "10-25 minutes (downloads + 100 BV-BRC API calls).",
           ["data/ext_ebi_labels.parquet, data/ext_ebi_features.parquet", "data/ext_liverpool_labels.parquet, data/ext_liverpool_features.parquet", "tables/ext_cell_counts_ebi.csv, tables/ext_cell_counts_liverpool.csv", "tables/ext_family_prevalence.csv", "audit/ext_load_report.json"],
           "Read the printed report: detected columns must be the right ones; if a notes line says MISSING or a detected column looks wrong, send me the output, do not edit numbers.", "Re-run; downloads are cached in the session.", "I read it, then write amendment 03 and notebook 24 (one-shot evaluation)."),
    md("## 0. Bootstrap"), code(BOOT), code(RESTORE),
    code('''
import requests, re, json, io, zipfile, pandas as pd, numpy as np
import external as X, bvbrc
H = {"User-Agent": "amrshift-load"}
EXT = os.path.join("/kaggle/working" if os.path.isdir("/kaggle/working") else cfg.ROOT, "ext_downloads"); os.makedirs(EXT, exist_ok=True)
def dl(url, name, timeout=900):
    path = os.path.join(EXT, name)
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return path
    try:
        with requests.get(url, stream=True, timeout=timeout, headers=H) as r:
            r.raise_for_status()
            with open(path, "wb") as f:
                for ch in r.iter_content(1 << 20):
                    f.write(ch)
        return path
    except Exception as e:
        print("DOWNLOAD FAILED", url, repr(e)[:200]); return None
REPORT = {}
OVER_PH, OVER_GT = {}, {}      # fill ONLY if the printed detection is wrong, e.g. {"id": "biosample_accession"}; see 17c output
'''),
    md("## 1. BV-BRC side: BioSample accessions of the frozen benchmark genomes and v2 family prevalence"),
    code('''
lab = PL.load_shards("labels_v1"); ids = lab["genome_id"].astype(str).unique(); print(len(ids), "benchmark genomes")
try:
    BS = X.bvbrc_biosamples(ids, bvbrc.api_get); print("BioSample accessions retrieved for", int(BS.biosample_accession.notna().sum()), "of", len(ids))
except Exception as e:
    BS = pd.DataFrame(columns=["genome_id", "biosample_accession"]); print("BV-BRC genome query failed:", repr(e)[:300])
REPORT["bvbrc_biosample_coverage"] = float(BS.biosample_accession.notna().mean()) if len(BS) else 0.0
PL.save_table(BS, "ext_bvbrc_biosamples")
V2 = PL.load_shards("features_v2").drop(columns=["species"], errors="ignore").drop_duplicates("genome_id"); V2["genome_id"] = V2["genome_id"].astype(str)
V2 = V2.set_index("genome_id").fillna(0).astype(np.uint8)
_l = lab.drop_duplicates("genome_id"); SPM = pd.Series(_l["species"].values, index=_l["genome_id"].astype(str).values)
print("v2 families:", V2.shape[1])
'''),
    md("## 2. EBI AMR Portal"),
    code('''
def run_ebi():
    BASE = "https://ftp.ebi.ac.uk/pub/databases/amr_portal/releases/"
    try:
        txt = requests.get(BASE, headers=H, timeout=120).text; rels = sorted(l.strip("/") for l in re.findall(r'href="([^"?#]+)"', txt) if re.match(r"\\d{4}-\\d{2}/?$", l))
    except Exception as e:
        print("EBI listing failed", repr(e)[:200]); return None
    REL = rels[-1]; print("release:", REL); REPORT["ebi_release"] = REL
    pp = dl(f"{BASE}{REL}/phenotype.parquet", f"ebi_{REL}_phenotype.parquet"); gp = dl(f"{BASE}{REL}/genotype.parquet", f"ebi_{REL}_genotype.parquet")
    if not (pp and gp):
        return None
    phen, geno = pd.read_parquet(pp), pd.read_parquet(gp); print("phenotype", phen.shape, "genotype", geno.shape)
    L, F, rep = X.harmonise_ebi(phen, geno, OVER_PH, OVER_GT); REPORT["ebi"] = rep
    print(json.dumps(rep, indent=1, default=str)[:6000])
    if L.empty:
        print("NO LABELS PRODUCED: read the notes above"); return None
    idbs = bool(L["id"].astype(str).str.match(r"^SAM[NED]").mean() > 0.9); print("external id looks like a BioSample:", idbs); REPORT["ebi_id_is_biosample"] = idbs
    L = X.overlap_flag(L, BS, id_is_biosample=idbs)
    src = L["source"].astype(str).str.lower(); L["source_mentions_bvbrc"] = src.str.contains("bv-brc|bvbrc|patric")
    # conservative overlap rule: BioSample match OR the portal says the record came from BV-BRC/PATRIC (only 77% of our genomes have a BioSample)
    L["in_bvbrc_biosample"] = L["in_bvbrc"]; L["in_bvbrc"] = L["in_bvbrc"].astype(bool) | L["source_mentions_bvbrc"]; print("rows excluded as overlap (BioSample OR source):", float(L["in_bvbrc"].mean())); REPORT["ebi_overlap_rule"] = "biosample OR source mentions BV-BRC/PATRIC"
    print("rows flagged in BV-BRC by BioSample:", L["in_bvbrc"].mean() if idbs else "n/a (no BioSample id)", "| rows whose source says BV-BRC/PATRIC:", float(L["source_mentions_bvbrc"].mean()))
    cc = X.cell_counts(L); cc.to_csv(os.path.join(P["tables"], "ext_cell_counts_ebi.csv"), index=False); print(cc.to_string())
    PL.save_table(L, "ext_ebi_labels"); PL.save_table(F, "ext_ebi_features")
    REPORT["ebi_family_coverage"] = X.family_coverage(F, V2); print("family coverage:", json.dumps(REPORT["ebi_family_coverage"])[:1500])
    return L, F
EBI = run_ebi()
'''),
    md("## 3. Family prevalence: BV-BRC versus EBI (one row per species and family)"),
    code('''
if EBI:
    L, F = EBI; Fi = F.set_index("id"); rows = []
    for sp in X.CELLS:
        idx = L[L.species == sp]["id"].unique()
        if len(idx) == 0:
            continue
        b = V2.loc[[g for g in V2.index if SPM.get(g) == sp]]
        e = Fi.reindex(idx).fillna(0)
        for fam in sorted(set(b.columns) | set(e.columns)):
            rows.append({"species": sp, "family": fam, "bvbrc": float(b[fam].mean()) if fam in b else np.nan, "ebi": float(e[fam].mean()) if fam in e else np.nan, "n_bvbrc": len(b), "n_ebi": len(e)})
    fp = pd.DataFrame(rows); fp["abs_diff"] = (fp.bvbrc - fp.ebi).abs(); fp.to_csv(os.path.join(P["tables"], "ext_family_prevalence.csv"), index=False)
    print(fp.sort_values("abs_diff", ascending=False).head(25).round(3).to_string())
else:
    print("EBI not loaded; skipping")
'''),
    md("## 4. Liverpool E. coli (disk S/I/R only; MIC rows are not converted - no breakpoints chosen after the fact)"),
    code('''
def run_liv():
    LP = "https://datacat.liverpool.ac.uk/3008/"
    tidy = dl(LP + "2/meta_data_tidy.txt", "liverpool_meta_data_tidy.txt"); ann = dl(LP + "3/annots.zip", "liverpool_annots.zip")
    if not (tidy and ann):
        return None
    L, F, rep = X.load_liverpool(tidy, ann); REPORT["liverpool"] = rep; print(json.dumps(rep, indent=1, default=str)[:3000])
    if L.empty:
        print("NO LIVERPOOL LABELS: read the report"); return None
    cc = X.cell_counts(L); cc.to_csv(os.path.join(P["tables"], "ext_cell_counts_liverpool.csv"), index=False); print(cc.to_string())
    PL.save_table(L, "ext_liverpool_labels"); PL.save_table(F, "ext_liverpool_features")
    REPORT["liverpool_family_coverage"] = X.family_coverage(F, V2); return L, F
try:
    LIV = run_liv()
except Exception as e:
    import traceback; traceback.print_exc(); print("LIVERPOOL FAILED (EBI results are already saved):", repr(e)[:300]); LIV = None
write_json(os.path.join(cfg.ROOT, "audit", "ext_load_report.json"), REPORT)
PL.write_stage("23", True, notes=["ebi loaded" if EBI else "ebi NOT loaded", "liverpool loaded" if LIV else "liverpool NOT loaded"], config={})
'''),
], internet=True)

import nb_22b  # noqa: E402
nb_22b.register(add, header, md, code, BOOT, RESTORE, CODE_DS)
import nb_ext2  # noqa: E402
nb_ext2.register(add, header, md, code, BOOT, RESTORE, CODE_DS)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for fn, (cells, net) in NB.items():
        write_notebook(os.path.join(OUT, fn), cells, internet=net)
        print("wrote", fn)
