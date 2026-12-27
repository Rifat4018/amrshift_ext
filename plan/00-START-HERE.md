# START HERE - run notebooks 00, 01 and 02 first (about 1-2 hours of your time, mostly waiting)

## Status of this code (read this before you trust anything)
- **Tested offline, on SYNTHETIC data:** the whole chain 00-12 (`tools/run_notebooks.py`), splits and leakage guards (a planted genome leak, a planted cluster leak and a tampered frozen file are each detected), resumability, baselines, LR / RF, calibration, gap analysis (it recovers a planted lineage effect), shortcut and drift analysis.
- **Tested against a FAKE BV-BRC API with planted defects** (`tools/test_audit.py`): the inclusion filters count exactly what was planted, ids such as `562.30` stay text, gene features and the gene -> drug map are built, sketching resumes and the too-slow guard refuses.
- **NEVER run against the real BV-BRC.** Endpoint names (`genome_amr`, `genome`, `sp_gene`, `genome_sequence`) and field names (`resistant_phenotype`, `evidence`, `genome_quality`, `collection_year`, `isolation_country`, `antibiotics`, `antibiotics_class`, `property`) are from memory, as is the `genome_name` wildcard filter and the FASTA `Accept` header. A fake that I wrote cannot prove the real schema. Notebooks 00 and 02 print the real schema first.
- **Not exercised at all:** LightGBM, XGBoost (not installable in my workspace), the statsmodels mixed model (OLS fallback ran), the sourmash streaming path with a real FASTA (a fake sketcher was used), real data sizes and run times.
- **No number in the synthetic runs is a result.** The BV-BRC data-use terms were not checked (audit/data_provenance.csv says NOT CHECKED).

## A. Data and code
1. **There is no file to download for the data.** Notebook 02 pulls it live from BV-BRC: site https://www.bv-brc.org, API https://www.bv-brc.org/api, bulk files https://ftp.bvbrc.org (not used by this code). Kaggle -> Settings -> **Internet: On** is required for notebooks 00, 02, 04 and (modes `cgmlst` and `sketch`) 05; Kaggle may ask you to verify your phone number.
2. Kaggle -> **Datasets -> New Dataset**. Name it `amrshift-ext-code`. Upload the **contents** of the `amrshift_ext` folder (`config.py`, `rp_utils.py`, `bvbrc.py`, ..., `tools/`, `plan/`, `notebooks/`), not the zip wrapper. Set it **Private**.

## B. Run the notebooks (use ONE account first)
For each notebook: Kaggle -> **Code -> New Notebook -> File -> Import Notebook** -> choose the `.ipynb` from `notebooks/`.
Right panel -> **Add Data** -> attach `amrshift-ext-code` (and the output of the previous notebook where the header says so). Settings: **Accelerator: None**, **Persistence: Files only**, Internet as the header says.
1. `00_environment_and_resource_audit` (Internet On) -> Run All. Every line of the last cell must say OK, and the API pre-flight must succeed. If it fails, copy the printed error to me.
2. `01_literature_and_novelty_audit` -> Run All. **NOT READY is the correct first answer.** It creates `literature/lit_entries.csv` for you to fill; see "Before you spend quota" below.
3. `02_bvbrc_count_audit` (Internet On) -> Run All. Read the printed field names and per-drug tables. Then **Save Version -> Save & Run All (Commit)**.
4. Open the Output tab and download `audit/go_no_go.json`, all `audit/counts_*.csv`, `audit/api_preflight.json`, `manifests/environment_manifest.json`.

## C. Send me
`go_no_go.json`, the `counts_*` CSVs, `api_preflight.json`, `environment_manifest.json` (and the notebook 02 log if anything printed an error). I will decide species and drugs from those, and fix any field-name mismatch against the real schema, not before.

## D. After the gate (details in RUN_ORDER.md)
03 labels -> 04 gene features and 05 lineage (any order, one species per account if you split) -> 06 freeze splits (needs **every** species' outputs attached; it runs once and refuses to run again) -> 07 baselines and 08 ML (parallel accounts) -> 09 -> 10 -> 11 -> 12.

## Before you spend quota (honest advice)
- Fill `literature/lit_entries.csv` and write `literature/novelty_verdict.md` **before notebooks 06-12**. The plan itself rates novelty as moderate. The claim that a matching nanopore AMR benchmark appeared on 3 November 2026 came from other AIs and is unverified: search for it, then keep or drop it. Until you have read the close papers, write "not found in the work reviewed", never "first".
- Fluoroquinolone-type drugs will look like large generalization gaps partly because specialty-gene presence misses chromosomal point mutations. That measures the feature set, not only the evaluation. Keep them as a labelled case and out of pooled means (or report both).
- The hardest protocols (S2c, S4, S3) may lose most cells to the minimum-size rules. `splits/split_skipped.csv` shows how many; report it.

## If something breaks
- `code package not found`: the code dataset is not attached. Add Data -> `amrshift-ext-code`.
- `no column for ...; columns present: [...]`: a field name differs from my assumption. Send me the list; do not edit blindly.
- `splits_v1 already exists`: the guard is working. Attach the earlier output instead of regenerating.
- `no cgMLST hierarchical-cluster fields` or coverage < 90%: notebook 05 refuses; use `MODE = "sketch"` or `"mlst"`.
- `streaming too slow`: set `MODE = "mlst"` in notebook 05 and say so in the paper (lineage becomes flat sequence-type groups, no threshold sensitivity).
- Session timeout: just run again; finished jobs, sketches and tables are skipped.
- `sourmash` missing: `!pip install sourmash` at the top of notebook 05 (Internet On).
