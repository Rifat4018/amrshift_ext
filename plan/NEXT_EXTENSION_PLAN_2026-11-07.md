# Plan B: what is left and how to make it a strong paper (written 2026-11-07, after notebook 10)

## 0. What notebook 10 showed (and what it did NOT show)

Real findings (CI excludes 0 in 96-100% of cells for S2, S3, S4; ML models ~0.93 BA at S0):
- Time-forward (S2) costs ~0.16 BA, geography (S3) ~0.12, lineage+time (S4) ~0.165.
- Lineage hold-out alone (S1) costs little: ~0.045 at the 0.97 threshold, ~0.014 at 0.999, and only 17-65% of cells have a CI above zero. So "lineage leakage" is a SMALL effect here. The honest headline is "time and place, not lineage". Do not write the paper around lineage unless later checks change this.
- S2c ~ S2: removing near-clones does not remove the time gap.
- Learners ~ equal (LR_L1/L2, XGB, LGBM, RF within ~0.02). Logistic regression is as good as boosting.

Problems that must be fixed before any claim is made:
1. R0 (rule-based baseline) is broken. In 17 of 24 cells it predicts everything resistant or everything susceptible (BA = 0.50). The gene->drug map is flagging genes present in nearly every genome. Without a working R0 the "ML vs rules" comparison is a strawman. Fix: build the map from a stricter source set (CARD/NDARO hits only, exclude efflux/regulator/housekeeping products, require gene present in <90% of genomes), re-run 07 (R0 only, minutes), and report R0 honestly even if ML still wins.
2. S. aureus cefoxitin S2: AUROC 0.33 (below chance), n pooled = 5378. Either real concept drift (mecA relation changing) or a pooling artefact (folds with different score offsets). Check per fold before reporting; report per-fold AND pooled metrics for S2.
3. S. aureus uses flat MLST: its four S1 thresholds are identical, and S4@0.97 = S4@0.99. Count it as ONE threshold, say so in the paper.
4. Mixed model: p-values treat 9 models x cell as independent rows, so SEs are too small, and it hit a boundary warning. Use the cluster bootstrap CIs as the primary inference; keep the mixed model as a descriptive summary.
5. Fluoroquinolones (point mutations gyrA/parC): gene-presence features cannot see them; report separately (already planned).
6. Still open: BV-BRC data-use terms; literature/novelty gate (notebook 01) not ready; no external data.

## 1. Extensions, ranked by value per effort

A. Must do (cheap, no new data)
 1. Fix R0 and re-run (see above). ~1 h work.
 2. Per-fold S2 report + fold-wise AUROC sign check. Minutes.
 3. Time-forward diagnostic: is the S2 drop from label drift (prevalence change), feature drift (gene frequency change) or concept drift (association change)? Notebook 11 already has label-drift strata; add a feature-drift (population stability index per gene) and an "oracle retrain on recent years" curve (train up to year t, test t+1, rolling).
 4. McNemar (paired, same test rows, S0-vs-shifted not valid; use it for model-vs-model on the same split), Holm-corrected. Secondary only, because predictions are correlated within lineage.
 5. Ablation: (a) features: genes only vs genes + cluster id vs cluster id only (K0), (b) C/regularisation, (c) with and without class weighting. All cheap on LR_L2.
 6. One simple ensemble (mean of LR_L2 + XGB + RF probabilities). Cheap; likely no gain (learners are already equal); report as a negative result.
 7. Explanation fidelity: top LR coefficients / XGB gain vs known resistance genes per drug (e.g. blaCTX-M/ceftazidime, mecA/cefoxitin, tet(*)/tetracycline, aac(3)/gentamicin). Report precision of top-k features against a CARD-derived list. Shortcut analysis (notebook 11) goes here.

B. Should do (moderate, new split only)
 8. Leave-one-BioProject-out (S5). Submitting lab / sequencing project is the most common real shortcut and is not captured by lineage, time or country. Needs bioproject in the genome table (check fetch), ~1 notebook.
 9. Calibration + conformal under shift (notebook 09, not yet run). Key practical message: do the intervals still cover at 90% under S2/S3?

C. External validation (answer to "is it necessary?")
 - Reviewers of a genotype-to-phenotype paper will ask for it. It is not required for a BENCHMARK paper whose claim is "estimates under random splits are optimistic", because the within-database gap is itself the finding. It becomes necessary if you claim a model that "generalises".
 - The cheapest honest version: a second source of the same task, never touched during development, used ONCE at the end:
   * NCBI Pathogen Detection / AST browser isolates with AMR phenotype (different submitters, overlaps with BV-BRC partly; must deduplicate by BioSample/genome accession).
   * PATRIC/BV-BRC genomes added after the freeze date (a true temporal holdout: re-pull later and keep only new accessions).
 - Recommended: the post-freeze BV-BRC pull (easy, no new access terms, true prospective test). Pre-register in an amendment BEFORE pulling.
 - Do NOT add more species/drugs now. More cells does not make the paper deeper.
 - "Another dataset for cross-check" should be the same thing as external validation; do not do both separately.

D. Skip
 - Deep learning / protein language models: no evidence they help here; reviewers may ask but the claim does not need them.
 - Whole-genome k-mer features: only if you want to address fluoroquinolones; large cost.

## 2. What a high-level paper needs

Claim (proposed, to be confirmed by the checks above): "Random cross-validation overstates genotype-based AMR prediction; most of the loss comes from time and geography, not lineage; simple models are as good as complex ones; a working rule-based baseline is strong/weak at X; intervals are/aren't valid under shift."

Figures (only these, one per question):
 F1 framework/pipeline diagram (data -> cleaning -> splits -> models -> metrics)
 F2 data overview: cells x n x prevalence, year and country spread
 F3 main result: BA at S0 vs S1/S2/S3/S4 per species (paired dots or heatmap species x drug x protocol)
 F4 gap with bootstrap CIs (forest plot), shows lineage small / time large
 F5 model comparison (R0, K0, LR, RF, XGB) per protocol
 F6 drift decomposition (label / feature / concept)
 F7 calibration and conformal coverage under shift
 F8 explanation fidelity / shortcut features
Tables:
 T1 cell inventory (n, prevalence, years, countries, lineage method)
 T2 protocol definitions and sizes
 T3 main metrics (S0 and each shifted protocol; bold best only)
 T4 gap with CIs
 T5 baselines vs learners (R0 fixed)
 T6 ablations, T7 McNemar/Holm (supplementary), T8 external/post-freeze validation
Supplement: per-cell full tables, split diagnostics, label-cleaning audit, failed/skipped cells, data-use statement, code+freeze hashes.

## 3. Notebook 13 (assets only)

One notebook that reads outputs of 06-12 and writes ONLY figures (PNG+PDF) and tables (CSV+LaTeX) into /kaggle/working/paper_assets/, nothing else. Build after the checks in section 0 are fixed, so figures are not redrawn.

## 4. Order of work

 1. Fix R0, per-fold S2 check (me), re-run 07-R0 and 10.
 2. Run 09 and 11 (user).
 3. Write amendment 02: S5, ablations, McNemar, ensemble, external set, all dated BEFORE seeing those results.
 4. Build S5 + ablation + explanation notebooks, run.
 5. External (post-freeze) pull and one-shot evaluation.
 6. Notebook 13 assets, then paper (framework figure first, per-question results prose).
 7. Before submitting: literature gate (notebook 01), data-use terms.
