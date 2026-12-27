"""Calibration per protocol (from stored predictions) and split-conformal coverage under S2 / S3 / S4.

Conformal: for each S2/S3/S4 split, fit LR_L2 on 80% of the training rows (random, seed 11), calibrate the nonconformity score
1 - p(true class) on the other 20%, and report empirical coverage and mean set size on the test set at ALPHA. Exchangeability does
not hold under shift; coverage below 1 - ALPHA is the finding, not a bug.
"""
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

import config as cfg
from metrics import binary_metrics

warnings.filterwarnings("ignore")


def calibration_table(P):
    rows = []
    for (sp, drug, proto, model, seed), g in P.groupby(["species", "drug", "protocol", "model", "seed"]):
        m = binary_metrics(g.y_true, g.y_score)
        rows.append({"species": sp, "drug": drug, "protocol": proto, "model": model, "seed": seed, "brier": m["brier"], "ece": m["ece"], "n": m["n"]})
    return pd.DataFrame(rows)


def conformal(data, species=None, drugs=None):
    rows, rng = [], np.random.RandomState(11)
    for sp, drug in data.cells(species, drugs):
        d, F = data.cell(sp, drug)
        for proto, sid, tr, te in data.store.iter_splits(sp, drug, ["S2", "S3", "S4"]):
            tr = rng.permutation(tr)
            k = int(0.8 * len(tr))
            fit, cal = tr[:k], tr[k:]
            keep = F.loc[fit].columns[(F.loc[fit].sum(axis=0) > 0).values]
            yf, yc, yt = d.loc[fit, "y"].values, d.loc[cal, "y"].values, d.loc[te, "y"].values
            if len(keep) == 0 or len(np.unique(yf)) < 2 or len(cal) < 20:
                continue
            m = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced").fit(F.loc[fit, keep].values, yf)
            pc, pt = m.predict_proba(F.loc[cal, keep].values)[:, 1], m.predict_proba(F.loc[te, keep].values)[:, 1]
            s_cal = 1 - np.where(yc == 1, pc, 1 - pc)
            q = np.quantile(s_cal, min(1.0, np.ceil((len(s_cal) + 1) * (1 - cfg.ALPHA)) / len(s_cal)), method="higher")
            in_r, in_s = (1 - pt) <= q, pt <= q
            covered = np.where(yt == 1, in_r, in_s)
            rows.append({"species": sp, "drug": drug, "protocol": proto, "split_id": sid, "alpha": cfg.ALPHA, "coverage": covered.mean(),
                         "mean_set_size": (in_r.astype(int) + in_s.astype(int)).mean(), "n_test": len(te), "target_coverage": 1 - cfg.ALPHA})
    return pd.DataFrame(rows)
