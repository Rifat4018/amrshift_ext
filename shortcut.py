"""Shortcut analysis and label-drift analysis.

Shortcut: refit RF on one representative split per protocol (first S0 fold, first S1 fold at MID_T, first S2 origin); permutation
importance on the test fold, split into genes annotated for this drug / class versus all other genes. Lineage reliance: Spearman
correlation of RF scores with a leave-one-out cluster resistance rate (a lineage proxy), and the AUROC of that proxy alone.
Label drift: prevalence and rule-based (R0_class) balanced accuracy stratified by laboratory method, testing standard (CLSI / EUCAST) and, if present, testing-standard year.
"""
import warnings

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score

import config as cfg
from metrics import binary_metrics

warnings.filterwarnings("ignore")


def loo_cluster_rate(d, cl):
    c = cl.loc[d.index, f"cl_{cfg.MID_T}"].values
    s = d["y"].groupby(c).transform("sum").values
    n = d["y"].groupby(c).transform("size").values
    return pd.Series(np.where(n > 1, (s - d["y"].values) / np.maximum(n - 1, 1), d["y"].mean()), index=d.index)


def shortcut(data, species=None, drugs=None):
    rows = []
    for sp, drug in data.cells(species, drugs):
        d, F = data.cell(sp, drug)
        det = set(data.drug_genes(drug, F.columns)[1])
        proxy = loo_cluster_rate(d, data.cl)
        chosen = {}
        for proto, sid, tr, te in data.store.iter_splits(sp, drug, ["S0", "S1", "S2"]):
            if proto == "S1" and f"|t{cfg.MID_T}|" not in sid:
                continue
            chosen.setdefault(proto, (sid, tr, te))
        for proto, (sid, tr, te) in chosen.items():
            keep = F.loc[tr].columns[(F.loc[tr].sum(axis=0) > 0).values]
            yte = d.loc[te, "y"].values
            if len(keep) < 2 or len(np.unique(yte)) < 2:
                continue
            m = RandomForestClassifier(cfg.RF_TREES, min_samples_leaf=2, n_jobs=-1, random_state=cfg.SEEDS[0], class_weight="balanced")
            m.fit(F.loc[tr, keep].values, d.loc[tr, "y"].values)
            Xte = F.loc[te, keep].values
            pi = np.clip(permutation_importance(m, Xte, yte, n_repeats=cfg.PERM_REPEATS, random_state=cfg.SEEDS[0], scoring="roc_auc", n_jobs=1).importances_mean, 0, None)
            is_det = np.array([c in det for c in keep])
            sc, px = m.predict_proba(Xte)[:, 1], proxy.loc[te].values
            rows.append({"species": sp, "drug": drug, "protocol": proto, "split_id": sid, "n_determinant_genes_in_model": int(is_det.sum()),
                         "importance_share_determinants": pi[is_det].sum() / pi.sum() if pi.sum() > 0 else np.nan, "importance_total": pi.sum(),
                         "rf_auroc": roc_auc_score(yte, sc), "proxy_auroc": roc_auc_score(yte, px) if np.std(px) > 0 else 0.5,
                         "score_vs_lineage_proxy_spearman": spearmanr(sc, px).correlation if np.std(px) > 0 and np.std(sc) > 0 else np.nan,
                         "has_annotated_determinant": len(det) > 0})
    return pd.DataFrame(rows)


def label_drift(data, P):
    r0 = P[(P.model == "R0_class") & (P.protocol == "S0")].drop_duplicates(["species", "drug", "genome_id"])
    j = data.lab.merge(r0[["species", "drug", "genome_id", "y_pred"]], on=["species", "drug", "genome_id"], how="left")
    out = []
    for facet in ("laboratory_typing_method", "testing_standard", "testing_standard_year"):
        if facet not in j.columns or j[facet].isna().all():
            continue
        for (sp, drug, val), g in j.groupby(["species", "drug", facet]):
            if len(g) < 30:
                continue
            gy = g.dropna(subset=["y_pred"])
            acc = binary_metrics(gy.y, gy.y_pred.astype(float), gy.y_pred)["balanced_accuracy"] if gy.y.nunique() == 2 and len(gy) else np.nan
            out.append({"species": sp, "drug": drug, "facet": facet, "value": val, "n": len(g), "prevalence": g.y.mean(),
                        "median_collection_year": g.year.median(), "r0_balanced_accuracy": acc})
    byyr = data.lab.dropna(subset=["year"]).groupby(["species", "drug", "year"]).y.agg(["size", "mean"]).reset_index().rename(columns={"size": "n", "mean": "prevalence"})
    return pd.DataFrame(out), byyr
