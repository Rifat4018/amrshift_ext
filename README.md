# amrshift_ext - AMR prediction under lineage, time and geography shift (Plan B, BV-BRC)

Thirteen notebooks (00-12). Models are scikit-learn (plus LightGBM / XGBoost when installed); CPU only, no GPU anywhere.
Start with `plan/00-START-HERE.md`. Tests (no network, synthetic data only):
- `python tools/test_pipeline.py`   splits, planted-leak detectors, frozen-hash guard, resumability, baselines + ML, gap analysis recovers a planted lineage effect (about 1 min)
- `python tools/test_audit.py`      audit filters vs planted defects in a FAKE BV-BRC API, gene features, sketch resume / too-slow refusal (seconds)
- `python tools/build_notebooks.py` regenerate `notebooks/` from the definitions
- `python tools/run_notebooks.py 00_... 01_... ... 12_...`   the whole chain, offline, SMOKE=True (about 1.5 min)

Design in one paragraph: the statistical unit is a species x drug cell. Labels come from laboratory evidence only (Resistant / Susceptible, genome quality Good, conflicts dropped).
Features are BV-BRC specialty-gene presence. Genomes are grouped into lineages at four ANI-like thresholds (precomputed cgMLST hierarchical clusters by default; stream-and-sketch or flat MLST as alternatives). Five protocols are frozen once
(S0 random, S1 lineage-held-out, S2 time-forward with an S2c near-clone-removed variant, S3 leave-one-country-out, S4 lineage + time) and every protocol of a cell uses the same genomes.
Two rule-based baselines (R0) and two lineage-prior baselines (K0) sit next to LR / RF / LightGBM / XGBoost. Every metric in the final tables is recomputed from stored
per-isolate predictions; gaps carry cluster-bootstrap intervals; a shortcut analysis and a label-drift analysis (laboratory method, testing-standard year) test whether apparent drift is lineage or breakpoint change.

Layout: flat modules at the package root (`config.py`, `rp_utils.py`, `pipeline.py`, `bvbrc.py`, `splits.py`, `models.py`, `runner.py`, `rstats.py`, `calib.py`, `shortcut.py`, `figs.py`, `synthetic.py`),
`notebooks/` (generated; each finds the code with `_find_code_root`), `tools/` (tests, builders, offline runner), `plan/`. Outputs go to `/kaggle/working/research_program/amrshift/`.
