"""Metrics, generalization gaps, cluster bootstrap and the summary model, computed from stored predictions only."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import config as cfg
from metrics import binary_metrics
from splits import proto_key

CELL = ["species", "drug"]


def add_keys(P):
    P = P.copy()
    P["key"] = [proto_key(p, s) for p, s in zip(P["protocol"], P["split_id"])]
    return P


def metric_table(P):
    """One row per cell x model x protocol key x seed, pooled over the folds / origins / countries of that key."""
    rows = []
    for (sp, drug, model, key, seed), g in P.groupby(CELL + ["model", "key", "seed"]):
        rows.append({"species": sp, "drug": drug, "model": model, "key": key, "seed": seed, **binary_metrics(g.y_true, g.y_score)})
    return pd.DataFrame(rows)


def seed_mean(T):
    num = [c for c in T.columns if c not in CELL + ["model", "key", "seed"]]
    return T.groupby(CELL + ["model", "key"], as_index=False)[num].mean()


def gap_table(M, metrics=("balanced_accuracy", "mcc", "auroc")):
    ref = M[M.key == "S0"].set_index(CELL + ["model"])
    rows = []
    for _, r in M[M.key != "S0"].iterrows():
        k = (r.species, r.drug, r.model)
        if k not in ref.index:
            continue
        row = {"species": r.species, "drug": r.drug, "model": r.model, "key": r.key}
        for m in metrics:
            row[f"{m}_S0"], row[f"{m}_shift"], row[f"gap_{m}"] = ref.loc[k, m], r[m], ref.loc[k, m] - r[m]
        rows.append(row)
    return pd.DataFrame(rows)


def _wmetrics(y, s, w):
    pred = (s >= 0.5).astype(int)
    tp, fn = (w * ((pred == 1) & (y == 1))).sum(), (w * ((pred == 0) & (y == 1))).sum()
    tn, fp = (w * ((pred == 0) & (y == 0))).sum(), (w * ((pred == 1) & (y == 0))).sum()
    sens = tp / (tp + fn) if tp + fn else np.nan
    spec = tn / (tn + fp) if tn + fp else np.nan
    bacc = np.nanmean([sens, spec]) if not (np.isnan(sens) and np.isnan(spec)) else np.nan
    try:
        auc = roc_auc_score(y, s, sample_weight=w) if len(np.unique(y[w > 0])) == 2 else np.nan
    except ValueError:
        auc = np.nan
    return bacc, auc


def bootstrap_gap_ci(P, cl, model, n_boot=None, seed=0):
    """Cluster bootstrap (clusters at MID_T resampled with replacement, same resample for S0 and the shifted key) of the gap in
    balanced accuracy and AUROC. Genome scores are averaged over seeds and repeated appearances."""
    n_boot = n_boot or cfg.BOOTSTRAP_B
    col = f"cl_{cfg.MID_T}"
    rng = np.random.RandomState(seed)
    rows = []
    for (sp, drug), g in P[P.model == model].groupby(CELL):
        gg = g.groupby(["key", "genome_id"], as_index=False).agg(y=("y_true", "first"), s=("y_score", "mean"))
        gg["cluster"] = gg["genome_id"].map(cl[col])
        clusters = gg["cluster"].unique()
        ci = pd.Index(clusters)
        ref = gg[gg.key == "S0"]
        if len(clusters) < cfg.MIN_BOOT_CELL_CLUSTERS or ref.empty:
            continue
        for key in [k for k in gg.key.unique() if k != "S0"]:
            sh = gg[gg.key == key]
            ir, is_ = ci.get_indexer(ref.cluster), ci.get_indexer(sh.cluster)
            boots = []
            for _ in range(n_boot):
                cnt = np.bincount(rng.randint(0, len(clusters), len(clusters)), minlength=len(clusters)).astype(float)
                a = _wmetrics(ref.y.values, ref.s.values, cnt[ir])
                b = _wmetrics(sh.y.values, sh.s.values, cnt[is_])
                boots.append([a[0] - b[0], a[1] - b[1]])
            boots = np.array(boots, float)
            pa = _wmetrics(ref.y.values, ref.s.values, np.ones(len(ref)))
            pb = _wmetrics(sh.y.values, sh.s.values, np.ones(len(sh)))
            rows.append({"species": sp, "drug": drug, "model": model, "key": key, "gap_bacc": pa[0] - pb[0],
                         "gap_bacc_lo": np.nanpercentile(boots[:, 0], 2.5), "gap_bacc_hi": np.nanpercentile(boots[:, 0], 97.5),
                         "gap_auroc": pa[1] - pb[1], "gap_auroc_lo": np.nanpercentile(boots[:, 1], 2.5),
                         "gap_auroc_hi": np.nanpercentile(boots[:, 1], 97.5), "n_boot": n_boot, "n_clusters": int(len(clusters))})
    return pd.DataFrame(rows)


def summary_model(M, metric="balanced_accuracy"):
    """metric ~ protocol key + model, random intercept per species x drug cell (statsmodels MixedLM). Without statsmodels:
    cell-demeaned OLS (point estimates only; the engine column says which one ran)."""
    d = M.dropna(subset=[metric]).copy()
    d["cell"] = d.species + "|" + d.drug
    try:
        import statsmodels.formula.api as smf
        m = smf.mixedlm(f"{metric} ~ C(key, Treatment('S0')) + C(model)", d, groups=d["cell"]).fit(reml=True)
        t = pd.DataFrame({"coef": m.params, "se": m.bse, "p": m.pvalues}).reset_index().rename(columns={"index": "term"})
        t["engine"] = "statsmodels.MixedLM"
        return t
    except Exception as e:
        X = pd.get_dummies(d[["key", "model"]]).astype(float).drop(columns=["key_S0"], errors="ignore")
        y = d[metric].values - d.groupby("cell")[metric].transform("mean").values
        Xc = X.values - X.groupby(d["cell"].values).transform("mean").values
        beta, *_ = np.linalg.lstsq(Xc, y, rcond=None)
        t = pd.DataFrame({"term": X.columns, "coef": beta})
        t["se"], t["p"] = np.nan, np.nan
        t["engine"] = f"cell-demeaned OLS fallback ({type(e).__name__})"
        return t


def rank_cells(G):
    ml = G[~G.model.str.startswith(("R0", "K0"))]
    r = ml.groupby(["species", "drug", "key"], as_index=False)["gap_balanced_accuracy"].mean() \
          .pivot_table(index=["species", "drug"], columns="key", values="gap_balanced_accuracy")
    r["mean_gap"] = r.mean(axis=1)
    return r.sort_values("mean_gap", ascending=False)
