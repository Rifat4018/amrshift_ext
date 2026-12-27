# PLAN B: Lineage-, time- and geography-aware evaluation of genotype-to-phenotype AMR prediction (BV-BRC)

**Working title:** How Much Does AMR Prediction Degrade Under Realistic Shift? A Lineage-, Time- and Geography-Aware Benchmark Across Species and Antibiotics.

**Status note:** Written without live browsing. Field names, thresholds and Kaggle limits come from memory. Notebook B00 must print the real schemas and counts, and every gate must be checked against them. The code author must adapt to what it finds and must never invent numbers.

---

## 0. Shared rules (paste into the code-generating account)

1. **Kaggle limits** (verify current values): about 20 GB in `/kaggle/working`, session cap roughly 9-12 h, weekly GPU quota per account. The core result needs no GPU.
2. **Passing data between accounts:** every notebook writes to `/kaggle/working/out/`. Save a version, create a private Kaggle Dataset from the output, share it with the other accounts. Each output folder has `manifest.json` (file names, row counts, SHA256, package versions, config hash) and `status.json` (PASS or FAIL).
3. **Frozen artifacts:** `labels_v1`, `clusters_v1` and `splits_v1` are written once and never regenerated.
4. **Seeds:** `[11, 22, 33, 44, 55]`, passed explicitly.
5. **Fail loudly:** assertions at the end of each notebook (no cluster on both sides of a lineage split, no NaN labels, expected columns).
6. **No fabricated results:** every table number comes from a saved predictions file; the final notebook recomputes metrics from predictions only.
7. **Fit inside the fold:** all transforms and tuning use training data only.
8. **Naming:** `B##_name.ipynb`. One Kaggle dataset per stage.

---

## 1. Scientific question and claims

- **Questions:**
  - How much do reported AMR-prediction results degrade when the test set is genetically distant (lineage-held-out), later in time, or from another geography?
  - Which species x antibiotic combinations have the largest generalization gaps?
  - Do models rely on lineage shortcuts rather than resistance determinants?
  - Does a rule-based gene lookup match or beat ML under shift?
- **Novelty is moderate.** Phylogeny-aware CV and temporal validation have been discussed in the AMR-ML literature. The claim here is the systematic multi-protocol, multi-species study with lab-only labels, shortcut analysis, calibration under shift and breakpoint-drift analysis. A literature check is required before committing.
- **Realistic target:** workshop, bioinformatics conference, or Q3 journal.
- **Scope:** no federated learning and no graph learning in this plan. Keep it clearly separate from any earlier AMR work.
- **Why not the nanopore benchmark:** a closely matching nanopore AMR benchmark was reported as published on 3 November 2026 (claim from other AIs; verify before citing).

## 2. Data

- **BV-BRC genome_amr table.** Fields to look for: `genome_id`, `antibiotic`, `resistant_phenotype`, `evidence`, `laboratory_typing_method`, `testing_standard`, `testing_standard_year`, `measurement_value`, `computational_method`.
- **BV-BRC genome table.** Fields: collection year, country, host, isolation source, MLST, genome quality, length, contigs.
- **Resistance features:** BV-BRC specialty-gene annotations (antibiotic-resistance property; sources such as CARD or NDARO) per genome.
- **Label inclusion rules (lock in B00):**
  - Laboratory-method evidence only; exclude computationally predicted and literature-derived records.
  - Phenotype Resistant or Susceptible. Intermediate excluded in the main analysis, used in a sensitivity analysis.
  - Genome quality "Good". Collection year and country required for the time and geography protocols.
  - Conflicting labels for one genome-antibiotic pair: drop and log.
- **Species (start with 3-4):** E. coli, K. pneumoniae, S. aureus, optionally Salmonella enterica. Decide from B00 counts.
- **Antibiotics:** per species keep drugs with at least about 500 labeled isolates and a minority class of at least about 10% (replace with numbers justified by B00). Aim for 5-8 per species.
- **Known limitation:** specialty-gene annotations may miss chromosomal point mutations, so fluoroquinolone resistance will probably predict worse from gene presence. Keep such drugs deliberately as a documented case.
- Record provenance and reuse terms in `data_provenance.csv`; check terms for any source-specific data.

## 3. Lineage and distance

Primary approach (decide after the B03 smoke test):
1. **Stream-and-sketch:** stream each genome FASTA, build a sourmash (or Mash-style) sketch on the fly, keep only the sketch, discard the FASTA. Split species across accounts. Verify download speed first: thousands of genomes at about 5 MB each is tens of GB of transfer.
2. **Fallback:** MLST sequence type from metadata plus gene-content Jaccard distance on annotation features.
3. Cluster hierarchically at several thresholds (for example about 99.9, 99.5, 99, 97% ANI-like). These define the groups for lineage-held-out splits and a near-clonal group for dedup checks.

## 4. Split protocols (frozen in `splits_v1`)

| ID | Protocol | Purpose |
|---|---|---|
| S0 | Random stratified | Naive reference, expected to be inflated |
| S1 | Lineage-held-out (GroupKFold by cluster, at each threshold) | Genetic generalization |
| S2 | Time-forward (train up to year Y, test after Y; rolling origins) | Temporal generalization |
| S3 | Geography-held-out (leave-one-country or region out) | Geographic generalization |
| S4 | Lineage + time combined | Hardest realistic scenario |

Assertions: no cluster on both sides for S1 and S4. For S2, run once as is and once with train/test near-clones removed; report both.

## 5. Models and baselines

- **R0:** rule-based lookup. Predict Resistant if any gene annotated for that drug (or class) is present.
- **K0:** nearest-neighbor or lineage-prior baseline. Predict the resistance rate of the nearest training genome or cluster, to expose phylogenetic confounding.
- **L:** logistic regression (L1 and L2).
- **T:** random forest, LightGBM, XGBoost.
- **N (optional):** small MLP, not needed for the core result.

Each species x drug x protocol x model is trained independently. Tune with grouped CV inside the training set only.

## 6. Metrics and analysis

- **Performance:** balanced accuracy, MCC, AUROC, AUPRC, sensitivity, specificity.
- **Clinically oriented errors:** very major error (predict S when truth is R, as a share of R) and major error (predict R when truth is S, as a share of S).
- **Calibration:** Brier and ECE per protocol; optional split-conformal coverage under S2 and S3.
- **Generalization gap:** `gap = metric(S0) - metric(Sk)` per species x drug, with cluster-bootstrap CIs.
- **Summary model:** mixed-effects regression of metric on protocol and model with a random effect for the species x drug cell.
- **Shortcut analysis:** share of importance (SHAP or permutation) on known resistance genes vs other features; correlation of predictions with lineage identity; does performance drop more when the model leans on non-resistance features?
- **Label-drift analysis:** stratify by laboratory method and `testing_standard_year`, because breakpoint changes can create apparent temporal drift that is really label drift.
- **Sensitivity:** include intermediate labels, drop low-count countries, vary cluster thresholds.

## 7. Notebook plan

### Stage 0: Feasibility (Master, CPU)

**B00_BVBRC_Count_Audit**
- Query the API with pagination. Apply the inclusion rules. Print real field names.
- Output counts per species x antibiotic x phenotype x year x country, genome quality, duplicate handling, typing methods, testing standards.
- Write `go_no_go.json`.
- **Gate:** proceed with a species only if it has at least about 4 drugs meeting the size and balance rules and usable year and country metadata. Choose final species and drugs here.

### Stage 1: Data build (Accounts 1-3, CPU, parallel by species)

**B01_Labels_and_Metadata**: final label table with quality flags, duplicates resolved. Save `labels_v1.parquet`.

**B02_Gene_Features**: pull specialty-gene annotations per genome, build the binary presence matrix (gene level and drug-class level). Save `features_genes_v1.parquet`. Report coverage (genomes with zero annotated genes) and limitations such as missing point mutations.

**B03_Sketch_and_Cluster**: smoke-test streaming speed on 20 genomes. If acceptable, sketch all selected genomes (split by species); otherwise use the MLST and gene-content fallback. Build distance matrices, cluster at several thresholds, write `clusters_v1.parquet`.

**B04_Freeze_Splits**: create S0-S4, write `splits_v1.parquet` plus diagnostics (train/test sizes, class balance per split, number of clusters, year and country distributions). Run leakage assertions.

### Stage 2: Experiments (Accounts 1-6, CPU, parallel by species and drug groups)

**B05_Baselines_R0_K0**: rule-based and lineage-prior baselines across all protocols.

**B06_ML_Models**: LR, RF, LightGBM, XGBoost across all protocols and seeds. Save per-isolate predictions: `genome_id, species, drug, protocol, split_id, model, seed, y_true, y_score, y_pred`.

**B07_Calibration_and_Conformal**: ECE and Brier per protocol; optional split-conformal coverage under S2 and S3.

### Stage 3: Analysis (Accounts 5-7)

**B08_Gap_Analysis**: generalization gaps and the mixed-effects summary; rank species x drug cells.

**B09_Shortcut_and_Label_Drift**: importance partition, lineage-prediction correlation, stratification by lab method and standard year.

**B10_Final_Analysis (Master)**: recompute every metric from saved predictions only. Tables, gap heatmap, performance-vs-protocol plots, VME/ME table, calibration plots, drift plots, `manifest.json`.

## 8. Account allocation

| Account | Work |
|---|---|
| Master | B00, B04, B10 |
| 1 | E. coli (B01-B03, then B06) |
| 2 | K. pneumoniae |
| 3 | S. aureus |
| 4 | Salmonella, or a second pass on the largest species |
| 5 | B05, B07 |
| 6 | B08, B09 |
| 7 | Spare / reruns |

## 9. Timeline

- **Day 1:** B00 gate, then B01 and B02; start the B03 smoke test.
- **Day 2:** B03, B04, then B05 and B06.
- **Day 3:** B07-B10 and results package.
- **Week 2:** literature check, stronger statistics, writing.

## 10. Failure modes

| Risk | Response |
|---|---|
| Too few lab-measured labels | Drop the species, or merge with a comparable drug class |
| Streaming genomes is too slow | Use the MLST and gene-content fallback and say so |
| Gene features miss mutation-driven resistance | Keep those drugs as an explicit case study |
| Time gaps explained by breakpoint changes | Report label drift as a result |
| Gaps are small | A small, well-measured gap is still a finding, but expect a lower venue tier |

## 11. Prompt skeleton for each notebook

> Implement notebook `<ID>` from this plan as a runnable Kaggle notebook (Python). Print actual schemas before using any column; do not hardcode column or file names without checking. Read inputs only from the frozen Kaggle datasets named in the plan. Fit all transforms inside training folds. End with assertions and write `status.json` and `manifest.json`. Never fabricate results. Save per-isolate predictions in the schema given. Stay under the session time limit and checkpoint intermediate outputs.
