# amrshift_ext: antimicrobial-resistance prediction under lineage, time and geographic shift

Code, frozen split definitions and result tables for the paper
**"Genotype-to-Phenotype Resistance Prediction Under Lineage, Time and Geographic Shift: A Frozen-Protocol Evaluation"**
(ICEEICT 2027, Paper ID 3031).

The study asks how much the accuracy of genome-based resistance predictors drops when the test isolates come from lineages, years or countries that the model has not seen, compared with the usual random split. It uses public BV-BRC records, a fixed protocol that is written once and hash-checked, and a descriptive comparison with a fixed rule table. Two external sources (EMBL-EBI AMR Portal, University of Liverpool *E. coli* set) are scored once with the frozen models.

> **Status.** The conference paper is a six-page evaluation study. The repository is the full workflow behind it. An extended version (journal) is in preparation; see [Planned extensions](#planned-extensions). Collaboration and questions are welcome through GitHub issues.

---

## 1. What is in the study

| Item | Content |
|---|---|
| Species | *Escherichia coli*, *Klebsiella pneumoniae*, *Salmonella enterica*, *Staphylococcus aureus* |
| Unit of analysis | a species x antibiotic **cell**; 24 cells, 19,886 genomes |
| Labels | laboratory susceptibility results only (Resistant / Susceptible); genome quality "Good"; isolates with conflicting results dropped |
| Features | BV-BRC specialty-gene annotations mapped to 55 acquired-determinant families (feature set **v2**); raw gene columns (**v1**) are kept for the artefact audit |
| Learners | L1 and L2 logistic regression, random forest, LightGBM, XGBoost (+ an ensemble) |
| Baselines | R0: fixed rule table of known determinants (descriptive, not independent); K0: lineage-majority and nearest-neighbour priors |
| Seeds | 11, 22, 33, 44, 55; decision threshold 0.5 |

### Cells (species and antibiotics)

- *E. coli*: amoxicillin/clavulanic acid, ampicillin, ceftazidime, ciprofloxacin, gentamicin, trimethoprim/sulfamethoxazole
- *K. pneumoniae*: ceftazidime, ciprofloxacin, gentamicin, meropenem, trimethoprim/sulfamethoxazole
- *S. enterica*: ampicillin, ceftriaxone, chloramphenicol, ciprofloxacin, streptomycin, tetracycline, trimethoprim/sulfamethoxazole
- *S. aureus*: cefoxitin, ciprofloxacin, clindamycin, erythromycin, gentamicin, tetracycline

## 2. Frozen protocol (splits)

All splits are written once (`splits_v1`), hashed with SHA-256 and verified before every analysis step. Every protocol of a cell uses the same genomes.

| Code | Name | Rule |
|---|---|---|
| S0 | random | stratified random folds (reference) |
| S1 | lineage held out | whole lineage clusters are held out, at four levels of the **BV-BRC cgMLST hierarchical clustering** (levels 100, 20, 5, 0; labelled 0.97, 0.99, 0.995, 0.999 in the paper) |
| S2 | time-forward | train on years up to a cut, test on later years; up to four forward origins per cell, each with at least 200 training and 100 test isolates |
| S2c | S2, near-clones removed | test isolates that are near-clones of a training isolate are removed |
| S3 | leave-one-country-out | countries with at least 100 isolates and at least 5% of the cell |
| S4 | lineage + time | lineage held out and later years |

**About the lineage labels.** The 0.97-0.999 labels are *names for cgMLST hierarchy levels*, not measured average nucleotide identities (the constant `ANI_THRESHOLDS` in `config.py` keeps this historical name). Cluster counts per species and level are in the supplement. *S. aureus* has only 78% cgMLST coverage, so its lineages are MLST sequence types (97% coverage) at all four levels.

## 3. Main findings (balanced accuracy, mean over 24 cells)

| Model | S0 random | S1 lineage (0.97) | S2 time | S3 country | S4 lineage+time (0.97) |
|---|---|---|---|---|---|
| LR (L2) | 0.902 | 0.879 | 0.794 | 0.840 | 0.790 |
| Random forest | 0.913 | 0.893 | 0.803 | 0.844 | 0.794 |
| LightGBM | 0.914 | 0.891 | 0.791 | 0.840 | 0.788 |
| XGBoost | 0.915 | 0.895 | 0.813 | 0.847 | 0.817 |
| Rule table (R0) | 0.816 | 0.824 | 0.826 | 0.809 | 0.837 |
| Nearest neighbour (K0) | 0.880 | 0.838 | 0.752 | 0.763 | 0.738 |

Random splits overstate generalisation by about 0.02 for new lineages, 0.065 for new countries and 0.10 for later years. The fixed rule table is far below the learners on random splits but level with or ahead of them under time shift. Without the four ciprofloxacin cells the logistic-regression gaps are 0.110 (time), 0.047 (country), 0.009 (lineage). About 40-60% of the time gap is a threshold/prevalence effect and the rest is lost ranking (notebook 42). Full numbers, per-cell intervals and calibration are in the paper and supplement.

## 4. Repository layout

```
config.py           constants: species, thresholds, seeds, model settings, CODE_VERSION
rp_utils.py         paths, hashing, registry/ledger, restore of earlier outputs
pipeline.py         stage I/O, frozen-artefact guard
bvbrc.py            BV-BRC API access, label cleaning, specialty-gene features
features_v2.py      55 acquired-determinant families (v2), rule table R0
splits.py           S0-S4 split construction, split diagnostics
models.py           LR / RF / LightGBM / XGBoost (settings in the supplement)
runner.py           fits every cell x model x seed, stores per-isolate predictions
metrics.py          balanced accuracy, VME/ME, ECE, AUROC, ...
rstats.py           gaps, cluster bootstrap, mixed-effects summary, ranking
reviewer.py         paired cluster bootstrap between learners, with/without
                    ciprofloxacin, threshold-versus-ranking split (notebook 42)
calib.py            calibration, split-conformal sets
shortcut.py         shortcut and label-drift analysis
extras.py, extras2.py   ablations, time diagnostics, explanation fidelity
external.py, ext_eval.py   external-source loading, audit, one-shot evaluation
assets*.py, figs.py        figures and tables for the paper
release.py          release manifest with file hashes
synthetic.py        synthetic data for offline tests (SMOKE mode)
notebooks/          Kaggle notebooks (each finds the code with _find_code_root)
tools/              tests, notebook builders, offline runner
plan/               analysis plan and dated amendments (kept as the protocol record)
```

## 5. Running it

**Environment.** Python 3.10+, CPU only. `pip install -r requirements.txt` (numpy, pandas, scikit-learn, scipy, matplotlib, requests; optional pyarrow, lightgbm, xgboost, statsmodels). No GPU is used anywhere. The notebooks were run on Kaggle; outputs go to `/kaggle/working/research_program/amrshift/`.

**Tests (no network, synthetic data only).**
```
python tools/test_pipeline.py     # splits, planted-leak detectors, frozen-hash guard, resumability, baselines, gap analysis
python tools/test_audit.py        # audit filters against a fake BV-BRC API
python tools/test_features_v2.py  # v2 feature families
python tools/test_external.py     # external-source loading and audit
python tools/build_notebooks.py   # regenerate notebooks/ from the definitions
python tools/run_notebooks.py 00_... 01_...   # offline chain, SMOKE=True
```

**Real run.** Attach the code folder as a Kaggle dataset, then run the notebooks in the order of `plan/RUN_ORDER.md`, attaching each notebook's output to the next one. Each notebook prints `CODE_VERSION`; if it is older than expected, the code dataset was not updated.

| Notebooks | Purpose |
|---|---|
| 00-02 | environment audit, literature gate, BV-BRC count audit |
| 03-06 | labels, gene features (v1), lineage clusters, **frozen splits** |
| 07-08 | baselines and learners on feature set v1 |
| 09-12 | calibration/conformal, gap analysis, shortcut and label-drift analysis (v1) |
| 13-16 | acquired-determinant features (v2), baselines, learners, gap analysis (v2) |
| 17-27 | external sources: probes, audit, freeze, EBI and Liverpool evaluation, internal-versus-external |
| 18-22b | time diagnostics, McNemar and ensemble, ablations, explanation fidelity, calibration, paper figures and tables |
| 41 | per-origin and per-protocol split sizes and prevalence |
| 42 | per-cell table of all models, means without ciprofloxacin, paired cluster bootstrap, threshold-versus-ranking split |

Runtime: notebook 15 (learners, v2) is the longest (about 2 hours on CPU); notebooks 41 and 42 take seconds and about 4 minutes.

## 6. Outputs and statistics

Every metric is recomputed from stored per-isolate predictions. Gaps carry cluster-bootstrap intervals (lineage clusters at level 0.99 are resampled, 200 resamples). Learners are compared with a paired cluster bootstrap of the balanced-accuracy difference; exact McNemar tests with Holm correction are kept as a secondary check, but they treat isolates as independent and only count cells. Notebooks 41 and 42 write the per-origin split tables, the per-cell table of all models, the means with and without the ciprofloxacin cells, the paired bootstrap and the threshold-versus-ranking split.

## 7. Scope and caveats

- **Scope of the features.** The benchmark is built on *acquired* resistance determinants as annotated by BV-BRC. Chromosomal point mutations (for example *gyrA/parC* changes behind fluoroquinolone resistance) are a separate annotation layer and are not part of feature set v2. Results for ciprofloxacin cells should be read with this in mind; the paper reports all means with and without them.
- **Rule table.** R0 was fixed after a first look at part of the data, so it is a descriptive comparison, not an independent one.
- **Test method and year are confounded** (changes of laboratory method and breakpoints over time), so part of the time gap may be a change of method rather than biology.
- **External sources.** The EBI portal overlaps BV-BRC; overlap was removed by BioSample and database field only, so sequence-level duplicates may remain. The Liverpool set is independent in origin but its overlap with BV-BRC is unverified.
- **Not clinical validation.** A balanced accuracy of 0.8-0.9 can coexist with very-major-error rates of 20-27% under shift.

## 8. Planned extensions

The following are planned for the extended (journal) version, and contributions or collaboration are welcome:

1. **Point-mutation feature layer (v3):** assembly-level calls of chromosomal resistance mutations (for example with AMRFinderPlus point-mutation mode) added as a versioned, frozen feature set, with the same protocol re-run.
2. **Independent rule baseline:** ResFinder and AMRFinderPlus rule tables fixed *before* scoring, replacing the descriptive R0 comparison.
3. **Sequence-level overlap check** between the external portal and BV-BRC.
4. Prospective, multi-site validation with recalibration on recent isolates.

## 9. Data and terms of use

No raw genomes or labels are stored here. Data are public: BV-BRC (labels and annotations, via its API), the EMBL-EBI AMR Portal and the University of Liverpool *E. coli* set. Users must follow the terms of use of each source. The notebooks download what they need at run time.

## 10. Citation

If you use this code or the tables, please cite the paper (reference to be added after the final-acceptance notification).

## 11. Contact

Please open a GitHub issue.

## 12. License

Released under the MIT License.

```text
MIT License

Copyright (c) 2026 Mohammad Rakibul Hasan Rifat

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
