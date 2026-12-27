"""Reviewer-requested analyses, computed from stored predictions only (no model is refitted).
1. per-cell table of every model and split, and means without ciprofloxacin cells;
2. paired cluster-bootstrap difference in balanced accuracy between learners (lineage clusters resampled);
3. threshold versus ranking loss: how much of a gap a test-set-optimal threshold would recover (diagnostic only)."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve, roc_auc_score

import config as cfg
from rstats import CELL, metric_table, seed_mean

KEYS_DEFAULT = ["S0", "S1@0.97", "S2", "S3", "S4@0.97"]
PAIRS_DEFAULT = [("LR_L2", "RF"), ("XGB", "RF"), ("XGB", "LR_L2"), ("XGB", "R0_rules"), ("LR_L2", "K0_nn")]


def per_cell_table(P):
    """Seed-averaged metrics per cell x model x key (same definition as the main tables: predictions pooled over folds and origins)."""
    return seed_mean(metric_table(P))


def means_without(M, drug_substring="ciprofloxacin", metric="balanced_accuracy", keys=None):
    keys = keys or KEYS_DEFAULT
    m = M[M.key.isin(keys)]
    allc = m.groupby(["model", "key"])[metric].mean().unstack("key")
    wo = m[~m.drug.str.contains(drug_substring, case=False)].groupby(["model", "key"])[metric].mean().unstack("key")
    out = pd.concat({"all_cells": allc, f"without_{drug_substring}": wo}, axis=1)
    return out, int(m[m.drug.str.contains(drug_substring, case=False)][CELL].drop_duplicates().shape[0])


def _ba_boot(y, pred, cnt_idx, cnt):
    w = cnt[cnt_idx]
    tp, fn = (w * (pred & (y == 1))).sum(), (w * (~pred & (y == 1))).sum()
    tn, fp = (w * (~pred & (y == 0))).sum(), (w * (pred & (y == 0))).sum()
    se = tp / (tp + fn) if tp + fn else np.nan
    sp = tn / (tn + fp) if tn + fp else np.nan
    return np.nanmean([se, sp])


def paired_cluster_bootstrap(P, cl, pairs=None, keys=None, n_boot=None, seed=0, min_clusters=None):
    """Difference in balanced accuracy (a minus b) per cell and key, with a cluster bootstrap: lineage clusters (level MID_T) are resampled with
    replacement and the same resample is applied to both models. Genome scores are averaged over seeds and repeated appearances."""
    pairs, keys = pairs or PAIRS_DEFAULT, keys or KEYS_DEFAULT
    n_boot = n_boot or cfg.BOOTSTRAP_B
    min_clusters = min_clusters or cfg.MIN_BOOT_CELL_CLUSTERS
    col = f"cl_{cfg.MID_T}"
    rng = np.random.RandomState(seed)
    models = sorted({m for p in pairs for m in p} & set(P.model))
    rows = []
    for (sp, drug), g in P[P.model.isin(models)].groupby(CELL):
        gg = g.groupby(["model", "key", "genome_id"], as_index=False).agg(y=("y_true", "first"), s=("y_score", "mean"))
        gg["cluster"] = gg["genome_id"].map(cl[col])
        for key in keys:
            for a, b in pairs:
                ga = gg[(gg.model == a) & (gg.key == key)].set_index("genome_id")
                gb = gg[(gg.model == b) & (gg.key == key)].set_index("genome_id")
                ids = ga.index.intersection(gb.index)
                if len(ids) < 30:
                    continue
                ya, sa, sb, cla = ga.loc[ids, "y"].values, ga.loc[ids, "s"].values, gb.loc[ids, "s"].values, ga.loc[ids, "cluster"].values
                if len(np.unique(ya)) < 2:
                    continue
                uc, inv = np.unique(cla.astype(str), return_inverse=True)
                if len(uc) < min_clusters:
                    continue
                pa, pb = sa >= 0.5, sb >= 0.5
                one = np.ones(len(uc))
                d0 = _ba_boot(ya, pa, inv, one) - _ba_boot(ya, pb, inv, one)
                bs = np.empty(n_boot)
                for i in range(n_boot):
                    cnt = np.bincount(rng.randint(0, len(uc), len(uc)), minlength=len(uc)).astype(float)
                    bs[i] = _ba_boot(ya, pa, inv, cnt) - _ba_boot(ya, pb, inv, cnt)
                lo, hi = np.nanpercentile(bs, 2.5), np.nanpercentile(bs, 97.5)
                rows.append({"species": sp, "drug": drug, "key": key, "a": a, "b": b, "diff_ba": d0, "lo": lo, "hi": hi,
                             "excludes_zero": bool(lo > 0 or hi < 0), "n_genomes": int(len(ids)), "n_clusters": int(len(uc)), "n_boot": n_boot})
    return pd.DataFrame(rows)


def count_cells(B):
    """Cells (of those tested) in which the paired interval excludes zero, split by direction."""
    B = B.copy()
    B["a_better"] = B.excludes_zero & (B.diff_ba > 0)
    B["b_better"] = B.excludes_zero & (B.diff_ba < 0)
    return B.groupby(["key", "a", "b"]).agg(cells=("drug", "size"), a_better=("a_better", "sum"), b_better=("b_better", "sum"),
                                            mean_diff=("diff_ba", "mean")).reset_index()


def threshold_decomposition(P, models=("LR_L2", "XGB"), keys=None):
    """Per cell x model x key: BA at the fixed 0.5 threshold, BA at the threshold that is best on the test rows (a diagnostic, not a usable model),
    and AUROC. gap_total = BA(S0) - BA(key); gap_threshold = BA_oracle(key) - BA(key), the part a re-set threshold would recover;
    gap_ranking = BA(S0) - BA_oracle(key), what no threshold can recover."""
    keys = keys or KEYS_DEFAULT
    rows = []
    for (sp, drug), g in P[P.model.isin(models)].groupby(CELL):
        for m in models:
            gm = g[g.model == m]
            gg = gm.groupby(["key", "genome_id"], as_index=False).agg(y=("y_true", "first"), s=("y_score", "mean"))
            vals = {}
            for key in keys:
                h = gg[gg.key == key]
                if h.empty or h.y.nunique() < 2:
                    continue
                y, s = h.y.values.astype(int), h.s.values
                pred = s >= 0.5
                se = (pred & (y == 1)).sum() / max((y == 1).sum(), 1)
                sp_ = (~pred & (y == 0)).sum() / max((y == 0).sum(), 1)
                fpr, tpr, _ = roc_curve(y, s)
                vals[key] = {"ba": (se + sp_) / 2, "ba_oracle": float(np.max((tpr + 1 - fpr) / 2)), "auroc": roc_auc_score(y, s)}
            if "S0" not in vals:
                continue
            for key, v in vals.items():
                if key == "S0":
                    continue
                rows.append({"species": sp, "drug": drug, "model": m, "key": key, "ba_S0": vals["S0"]["ba"], "ba": v["ba"], "ba_oracle": v["ba_oracle"],
                             "auroc": v["auroc"], "gap_total": vals["S0"]["ba"] - v["ba"], "gap_threshold": v["ba_oracle"] - v["ba"],
                             "gap_ranking": vals["S0"]["ba"] - v["ba_oracle"]})
    return pd.DataFrame(rows)
