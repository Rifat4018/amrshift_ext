"""Release manifest (hashes), licence table and the single numbers file that feeds the paper text. No number is typed by hand."""
import hashlib
import json
import os

import numpy as np
import pandas as pd


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def manifest(root, subs=("tables", "splits", "audit", "data", "figures", "paper"), max_mb=400):
    rows = []
    for sub in subs:
        base = os.path.join(root, sub)
        for dp, _, fns in os.walk(base):
            for fn in sorted(fns):
                p = os.path.join(dp, fn)
                if os.path.getsize(p) > max_mb * 1e6:
                    rows.append({"file": os.path.relpath(p, root), "bytes": os.path.getsize(p), "sha256": "skipped (large)"}); continue
                rows.append({"file": os.path.relpath(p, root), "bytes": os.path.getsize(p), "sha256": sha256(p)})
    return pd.DataFrame(rows)


LICENCES = """# Data and licence table (fill the TODO cells before submission)
| Source | Use | Licence / terms | Status |
|---|---|---|---|
| BV-BRC (https://www.bv-brc.org) | training and test data | TODO: read the BV-BRC data-use terms and cite the required papers | NOT CHECKED |
| EMBL-EBI AMR Portal / CABBAGE release 2026-07 | cross-source check | CC BY 4.0 (stated in the portal README / paper) | cite the portal and the CABBAGE paper |
| Liverpool clinical E. coli (762 isolates) | independent E. coli test | CC BY 4.0 (stated in the record README) | cite the dataset record |
| AMRFinderPlus | genotype calls of the external sets | public domain (NCBI) | cite |
"""


def _r(x, k=3):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), k)


def paper_numbers(tdir):
    """Reads whatever tables exist in `tdir` and returns a nested dict of every number the text may quote."""
    T = lambda n: pd.read_csv(os.path.join(tdir, n)) if os.path.exists(os.path.join(tdir, n)) else None
    out = {}
    M = T("metrics_by_cell_model_protocol_v2.csv")
    if M is not None:
        piv = M.groupby(["model", "key"]).balanced_accuracy.mean().unstack("key")
        out["mean_ba"] = {m: {k: _r(v) for k, v in r.items()} for m, r in piv.iterrows()}
        out["n_cells"] = int(M[["species", "drug"]].drop_duplicates().shape[0])
        out["gap_s0_minus"] = {m: {k: _r(r["S0"] - r[k]) for k in piv.columns if k != "S0"} for m, r in piv.iterrows() if "S0" in r}
    J = T("v1_vs_v2_paired.csv")
    if J is not None:
        g = J.groupby(["model", "key"])[["balanced_accuracy_v1", "balanced_accuracy_v2"]].mean()
        out["v1_vs_v2_gap"] = {}
        for m in sorted(set(J.model)):
            if (m, "S0") not in g.index:
                continue
            out["v1_vs_v2_gap"][m] = {k: {"v1": _r(g.loc[(m, "S0"), "balanced_accuracy_v1"] - g.loc[(m, k), "balanced_accuracy_v1"]),
                                          "v2": _r(g.loc[(m, "S0"), "balanced_accuracy_v2"] - g.loc[(m, k), "balanced_accuracy_v2"])} for k in ["S1@0.97", "S2", "S3", "S4@0.97"] if (m, k) in g.index}
    E = T("ensemble_vs_members_v2.csv")
    if E is not None:
        E = E.set_index("key"); out["ensemble_ba"] = {k: {m: _r(v) for m, v in r.items()} for k, r in E.iterrows()}
    Mc = T("mcnemar_summary_v2.csv")
    if Mc is not None:
        out["mcnemar_holm_significant_of_24"] = {f"{r.key}|{r.model_a}|{r.model_b}": int(r.significant_holm) for r in Mc.itertuples()}
    A = T("ablation_summary_v2.csv")
    if A is not None:
        A = A.set_index("variant"); out["ablation_ba"] = {v: {k: _r(x) for k, x in r.items()} for v, r in A.iterrows()}
    D = T("s2_drift_summary_v2.csv")
    if D is not None:
        out["drift"] = {"n_cells": int(len(D)), "median_psi_mean": _r(D.psi_mean.median()), "median_gap_vs_oracle": _r(D.gap_vs_oracle.median()),
                        "cells_gap_vs_oracle_gt_0.10": int((D.gap_vs_oracle > 0.10).sum())}
    F = T("fold_report_v2.csv")
    if F is not None:
        out["folds_auroc_below_chance"] = {"n": int(F.auroc_below_chance.sum()), "of": int(len(F))}
    R = T("r0_vs_ml_cells.csv")
    if R is not None:
        out["rules_vs_ml"] = {"cells": int(len(R)), "rule_better_ci_excl_zero": int((R.lo > 0).sum()), "ml_better_ci_excl_zero": int((R.hi < 0).sum()), "median_diff_ba": _r(R.diff_ba.median())}
    C = T("recal_s2.csv")
    if C is not None:
        out["recalibration_s2"] = {"splits": int(len(C)), "mean_ba_at_0.5": _r(C["ba_at_0.5"].mean()), "mean_ba_selected_threshold": _r(C["ba_at_selected"].mean()), "mean_ba_oracle_threshold": _r(C["ba_oracle_threshold"].mean())}
    S5 = T("s5_gap.csv")
    if S5 is not None and len(S5):
        out["s5_gap"] = {f"{r.model}|{r.key}": _r(r.mean_gap) for r in S5.itertuples()}
    for tag, fn in (("external_ebi", "ext_eval_ebi.csv"), ("external_liverpool", "ext_eval_liverpool.csv")):
        X = T(fn)
        if X is not None:
            ev = X[X.evaluated == True]
            out[tag] = {"cells_evaluated": int(ev[["species", "drug"]].drop_duplicates().shape[0]), "cells_listed": int(X[["species", "drug"]].drop_duplicates().shape[0]),
                        "mean_ba": {m: _r(g.balanced_accuracy.mean()) for m, g in ev.groupby("model")}}
    return out


def numbers_markdown(nums):
    lines = ["# Numbers generated from stored tables (do not edit by hand)", ""]
    def walk(d, pre=""):
        for k, v in d.items():
            if isinstance(v, dict):
                walk(v, pre + str(k) + " / ")
            else:
                lines.append(f"- {pre}{k}: {v}")
    walk(nums)
    return "\n".join(lines)
