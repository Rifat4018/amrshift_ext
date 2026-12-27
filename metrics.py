"""Metrics. VME = very major error (predicted S when truth is R, as a share of R); ME = major error (predicted R when truth is S, share of S)."""
import numpy as np


def ece_score(y, p, bins=10):
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    e = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(e)


def binary_metrics(y, score, pred=None, thr=0.5):
    from sklearn.metrics import average_precision_score, roc_auc_score
    y = np.asarray(y).astype(int)
    s = np.asarray(score, float)
    pred = (s >= thr).astype(int) if pred is None else np.asarray(pred).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    sens = tp / (tp + fn) if tp + fn else np.nan
    spec = tn / (tn + fp) if tn + fp else np.nan
    bacc = np.nanmean([sens, spec]) if not (np.isnan(sens) and np.isnan(spec)) else np.nan
    den = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = (tp * tn - fp * fn) / den if den > 0 else 0.0
    two = len(np.unique(y)) == 2
    auroc = roc_auc_score(y, s) if two and len(np.unique(s)) > 1 else (0.5 if two else np.nan)
    auprc = average_precision_score(y, s) if two else np.nan
    return {"n": int(len(y)), "prevalence": float(y.mean()), "balanced_accuracy": float(bacc), "mcc": float(mcc),
            "auroc": float(auroc), "auprc": float(auprc), "sensitivity": float(sens), "specificity": float(spec),
            "vme": float(fn / (tp + fn)) if tp + fn else np.nan, "me": float(fp / (tn + fp)) if tn + fp else np.nan,
            "brier": float(np.mean((s - y) ** 2)), "ece": ece_score(y, s)}


PRED_COLS = ["genome_id", "species", "drug", "protocol", "split_id", "model", "seed", "y_true", "y_score", "y_pred"]


def check_pred_schema(df):
    miss = [c for c in PRED_COLS if c not in df.columns]
    assert not miss, f"prediction table missing columns {miss}"
    assert not df["y_true"].isna().any(), "NaN y_true"
    assert not df["y_score"].isna().any(), "NaN y_score"
    assert set(np.unique(df["y_true"])) <= {0, 1}, "y_true not binary"
    assert df["y_score"].between(0, 1).all(), "y_score outside [0, 1]"
