# Run order, accounts and what to attach

Each notebook leaves its results under `/kaggle/working/research_program/amrshift/`. Save a version (Save & Run All), then attach that notebook's **output** in the next one (Add Data -> Notebook Output), or publish the output as a private dataset **without changing the folder structure** (`research_program/amrshift/...`) and attach it.
`restore_previous` copies the attached files into the new session, never overwriting, and merges the registry, ledger and `frozen_configs.json`.

| Order | Notebook | Account | Internet | Attach (besides the code dataset) | Result |
|---|---|---|---|---|---|
| 1 | 00 environment audit | Master | On | - | environment_manifest, api_preflight |
| 2 | 01 literature gate | Master | Off | 00 | lit_gate (NOT READY at first) |
| 3 | 02 count audit | Master (or one per species) | On | 00 | go_no_go, counts, audit_labels_raw |
| - | **decision** | you + me | | | species, drugs (optional SELECTION_OVERRIDE in 03) |
| 4 | 03 labels | one per species | Off | 02 | labels_v1__species |
| 5 | 04 gene features | one per species | On | 03 | features_genes_v1__species |
| 6 | 05 lineage | one per species | On for cgmlst and sketch | 03 | clusters_v1__species |
| 7 | 06 freeze splits | Master | Off | 03, 04, 05 of **every** species | splits_v1, frozen_configs.json |
| 8 | 07 baselines | 1-4, one species each (SPECIES = [...]) | Off | 06 | results/preds |
| 9 | 08 ML models | 1-4, one species each; split further with MODELS / PROTOCOLS | Off | 06 | results/preds |
| 10 | 09 calibration + conformal | 5 | Off | 06, then 07 + 08 of all accounts | tables |
| 11 | 10 gap analysis | 6 | Off | 06, 07, 08 | tables |
| 12 | 11 shortcut + label drift | 6 | Off | 06, 07, 08 | tables |
| 13 | 12 final analysis | Master | Off | 06-11 | tables, figures, paper/RESULTS_FROM_PREDICTIONS.md |

Rules kept from the original plan: frozen artifacts (`labels_v1`, `clusters_v1`, `features_genes_v1`, `gene_drug_map_v1`, `splits_v1`) are written once and hash-checked at the start of 07-12; seeds are explicit (cfg.SEEDS); every transform is fitted inside the training fold; no table number is typed by hand.

Timeline (original plan, unchanged): day 1 gate + 03/04 + lineage smoke test; day 2 05, 06, 07, 08; day 3 09-12; week 2 literature check, stronger statistics, writing. Notebook 08 is the long one; its run time on real data is unmeasured.

## Extension notebooks (2026-11-07, code v1n)
| Notebook | Internet | Attach (besides code) | Status |
|---|---|---|---|
| 13 features v2 | Off | 03, 04, 06 | done |
| 14 baselines v2 / 15 ML v2 | Off | 06, 13 | done |
| 16 gap analysis v2 | Off | 06, 07, 08, 13, 14, 15 | done |
| 17 / 17b external probes | On | - | done |
| 17c schema peek of EBI, Liverpool, NCBI | On | - | **run next** |
| 18 per-fold + time drift, 19 McNemar + ensemble | Off | 06, 13, 14, 15 | done |
| 20 ablations, 21 explanation fidelity | Off | 06, 13, 14, 15 | done |
| 22 calibration + conformal v2 | Off | 06, 13, 14, 15 | outputs not yet received |
| 23 load + audit external data (amendment 03) | On | 03, 13 (BV-BRC labels, v2 features), 17c optional | **run after 17c** |
| 24 one-shot external evaluation | Off | 14, 15 models + 23 outputs | NOT built; written after 23 is read and amendment 03 is confirmed |

## Notebooks 24-40 (amendment 03), added in v1o
See HOW_TO_RUN_24-40.md in the paper bundle folder. Not built: 28, 29 (post-freeze BV-BRC re-pull, redo in about 6 months), 37 (NCBI, schema unknown until 17c).
