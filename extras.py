"""Extension analyses (amendment 02): per-fold report, drift diagnostics, McNemar, ensemble, ablations, explanation fidelity.
Everything here works on feature set v2 (R.Data(feature_set="v2")) and the frozen splits; nothing re-splits.
"""
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

import config as cfg
from metrics import binary_metrics
from splits import proto_key

CELL = ["species", "drug"]


# ------------------------------------------------------------------ 1. per-fold report (pooled AUROC can hide sign flips)
def fold_report(P, models=("LR_L2", "RF", "XGB"), protocols=("S2", "S3", "S4")):
    """Per cell x model x protocol x split_id: n, prevalence, balanced accuracy, AUROC (seed-averaged scores). AUROC < 0.5 flagged."""
    rows = []
    P = P[P.model.isin(models) & P.protocol.isin(protocols)]
    for (sp, drug, model, proto, sid), g in P.groupby(CELL + ["model", "protocol", "split_id"]):
        g = g.groupby("genome_id", as_index=False).agg(y_true=("y_true", "first"), y_score=("y_score", "mean"))
        if len(g) < 20 or g.y_true.nunique() < 2:
            continue
        m = binary_metrics(g.y_true, g.y_score)
        rows.append({"species": sp, "drug": drug, "model": model, "protocol": proto, "split_id": sid, "n": m["n"], "prevalence": m["prevalence"],
                     "balanced_accuracy": m["balanced_accuracy"], "auroc": m["auroc"], "auroc_below_chance": bool(m["auroc"] < 0.5)})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ 2. drift diagnostics for S2 (time-forward)
def _psi_binary(a, b, eps=1e-3):
    """Population stability index of one binary feature between two samples."""
    pa, pb = np.clip(a.mean(), eps, 1 - eps), np.clip(b.mean(), eps, 1 - eps)
    return float((pa - pb) * np.log(pa / pb) + ((1 - pa) - (1 - pb)) * np.log((1 - pa) / (1 - pb)))


def drift_diagnostics(data, protocol="S2", species=None, drugs=None, seed=0):
    """Per S2 split: label drift (prevalence train vs test), feature drift (mean and max PSI over families),
    and three AUROCs that separate causes without claiming a formal decomposition:
      auc_forward     train on the past, test on the future (the S2 number)
      auc_in_dist     train on a random 80% of the past, test on the other 20% (no shift)
      auc_oracle      5-fold CV inside the test period only (what is learnable in the future at all)
    covariate drift is suggested when PSI is high but auc_forward ~ auc_oracle; concept drift when auc_forward << auc_oracle."""
    rows = []
    rng = np.random.RandomState(seed)
    for sp, drug in data.cells(species, drugs):
        d, F = data.cell(sp, drug)
        y = d["y"].astype(int)
        for proto, sid, tr, te in data.store.iter_splits(sp, drug, [protocol]):
            tr, te = np.asarray(tr), np.asarray(te)
            if len(tr) < 50 or len(te) < 30 or y[tr].nunique() < 2 or y[te].nunique() < 2:
                continue
            Xtr, Xte = F.loc[tr].values.astype(float), F.loc[te].values.astype(float)
            keep = Xtr.sum(0) + Xte.sum(0) > 0
            if keep.sum() == 0:
                continue
            Xtr, Xte = Xtr[:, keep], Xte[:, keep]
            psi = np.array([_psi_binary(Xtr[:, j], Xte[:, j]) for j in range(Xtr.shape[1])])

            def fit(X, yy):
                return LogisticRegression(C=1.0, max_iter=500, class_weight="balanced").fit(X, yy)
            ytr, yte = y[tr].values, y[te].values
            fwd = roc_auc_score(yte, fit(Xtr, ytr).predict_proba(Xte)[:, 1])
            idx = rng.permutation(len(tr)); cut = int(0.8 * len(tr))
            a, b = idx[:cut], idx[cut:]
            ind = roc_auc_score(ytr[b], fit(Xtr[a], ytr[a]).predict_proba(Xtr[b])[:, 1]) if len(set(ytr[a])) > 1 and len(set(ytr[b])) > 1 else np.nan
            from sklearn.model_selection import StratifiedKFold
            sc = []
            for a2, b2 in StratifiedKFold(5, shuffle=True, random_state=seed).split(Xte, yte):
                if len(set(yte[a2])) > 1 and len(set(yte[b2])) > 1:
                    sc.append(roc_auc_score(yte[b2], fit(Xte[a2], yte[a2]).predict_proba(Xte[b2])[:, 1]))
            rows.append({"species": sp, "drug": drug, "split_id": sid, "n_train": len(tr), "n_test": len(te),
                         "prev_train": float(ytr.mean()), "prev_test": float(yte.mean()), "label_drift": float(yte.mean() - ytr.mean()),
                         "psi_mean": float(psi.mean()), "psi_max": float(psi.max()),
                         "auc_forward": float(fwd), "auc_in_dist": float(ind), "auc_oracle": float(np.mean(sc)) if sc else np.nan})
    R = pd.DataFrame(rows)
    if len(R):
        R["gap_vs_in_dist"] = R.auc_in_dist - R.auc_forward
        R["gap_vs_oracle"] = R.auc_oracle - R.auc_forward
    return R


# ------------------------------------------------------------------ 3. McNemar model-vs-model, Holm corrected
def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    m = len(p)
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj


def mcnemar_table(P, pairs=(("LR_L2", "RF"), ("LR_L2", "XGB"), ("XGB", "RF"), ("LR_L2", "K0_cluster")), seed_pref=None):
    """Exact McNemar test on correctness of the 0.5-thresholded prediction for the SAME test rows (genome x split).
    Stochastic models use their first seed. Secondary analysis: errors are correlated within lineage, so p-values are optimistic;
    Holm correction is applied across all (cell, key, pair) tests."""
    P = P.copy()
    P["key"] = [proto_key(p, s) for p, s in zip(P["protocol"], P["split_id"])]
    first = P.groupby(CELL + ["model"])["seed"].transform("min")
    P = P[P.seed == first]
    P["ok"] = (P.y_pred == P.y_true).astype(int)
    rows = []
    for (sp, drug, key), g in P.groupby(CELL + ["key"]):
        w = g.pivot_table(index=["genome_id", "split_id"], columns="model", values="ok", aggfunc="first")
        for a, b in pairs:
            if a not in w or b not in w:
                continue
            x = w[[a, b]].dropna()
            n01 = int(((x[a] == 0) & (x[b] == 1)).sum())      # a wrong, b right
            n10 = int(((x[a] == 1) & (x[b] == 0)).sum())
            if n01 + n10 == 0:
                p = 1.0
            else:
                p = binomtest(n01, n01 + n10, 0.5).pvalue
            rows.append({"species": sp, "drug": drug, "key": key, "model_a": a, "model_b": b, "n": len(x), "a_wrong_b_right": n01,
                         "a_right_b_wrong": n10, "p": p, "acc_a": float(x[a].mean()), "acc_b": float(x[b].mean())})
    R = pd.DataFrame(rows)
    if len(R):
        R["p_holm"] = holm(R.p.values)
        R["significant_holm_0.05"] = R.p_holm < 0.05
    return R


# ------------------------------------------------------------------ 4. ensemble from stored predictions
def ensemble_preds(P, members=("LR_L2", "XGB", "RF"), name="ENS_mean"):
    """Mean probability of the members on identical rows. Deterministic members (one seed) are broadcast to every seed of the others."""
    keys = ["genome_id", "species", "drug", "protocol", "split_id"]
    parts = []
    stoch = [m for m in members if P[P.model == m].seed.nunique() > 1]
    seeds = sorted(P[P.model.isin(stoch)].seed.unique()) if stoch else [int(P.seed.min())]
    for sd in seeds:
        cols = []
        for m in members:
            g = P[P.model == m]
            g = g[g.seed == sd] if m in stoch else g[g.seed == g.seed.min()]
            if g.empty:
                continue
            cols.append(g.drop_duplicates(keys).set_index(keys)[["y_true", "y_score"]].rename(columns={"y_score": m}))
        if len(cols) < 2:
            continue
        ycol = cols[0]["y_true"]
        sc = pd.concat([c.drop(columns="y_true") for c in cols], axis=1, join="inner")
        out = sc.mean(axis=1).rename("y_score").to_frame().join(ycol, how="inner").reset_index()
        out["model"], out["seed"] = name, int(sd)
        out["y_pred"] = (out.y_score >= 0.5).astype(int)
        parts.append(out)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


# ------------------------------------------------------------------ 5. ablations on LR
def _lr(X, y, C=1.0, cw="balanced"):
    return LogisticRegression(C=C, max_iter=1000, class_weight=cw).fit(X, y)


def ablation(data, species=None, drugs=None, protocols=None):
    """LR on frozen splits under variants: genes (reference), genes+cluster, cluster-only, C in {0.01, 100}, no class weighting, L1.
    Cluster feature = one-hot of the training fold's clusters at cfg.MID_T (unseen clusters -> all zeros)."""
    rows = []
    cl = data.cl[f"cl_{cfg.MID_T}"]
    variants = ["genes", "genes+cluster", "cluster_only", "genes_C0.01", "genes_C100", "genes_no_class_weight", "genes_L1"]
    for sp, drug in data.cells(species, drugs):
        d, F = data.cell(sp, drug)
        y = d["y"].astype(int)
        acc = {v: {} for v in variants}
        for proto, sid, tr, te in data.store.iter_splits(sp, drug, protocols):
            tr, te = np.asarray(tr), np.asarray(te)
            if len(tr) < 30 or len(te) < 5 or y[tr].nunique() < 2:
                continue
            Xtr, Xte = F.loc[tr].values.astype(float), F.loc[te].values.astype(float)
            keep = Xtr.sum(0) > 0
            Xtr, Xte = Xtr[:, keep], Xte[:, keep]
            ctr, cte = np.asarray(cl.reindex(tr).astype(str), dtype=object), np.asarray(cl.reindex(te).astype(str), dtype=object)
            levels = np.array(sorted(set(ctr)), dtype=object)
            Ctr = (ctr[:, None] == levels[None, :]).astype(float)
            Cte = (cte[:, None] == levels[None, :]).astype(float)
            ytr = y[tr].values
            key = proto_key(proto, sid)
            for v in variants:
                if v == "genes" and Xtr.shape[1] == 0:
                    continue
                try:
                    if v == "genes":
                        s = _lr(Xtr, ytr).predict_proba(Xte)[:, 1]
                    elif v == "genes+cluster":
                        s = _lr(np.hstack([Xtr, Ctr]), ytr).predict_proba(np.hstack([Xte, Cte]))[:, 1]
                    elif v == "cluster_only":
                        s = _lr(Ctr, ytr).predict_proba(Cte)[:, 1]
                    elif v == "genes_C0.01":
                        s = _lr(Xtr, ytr, C=0.01).predict_proba(Xte)[:, 1]
                    elif v == "genes_C100":
                        s = _lr(Xtr, ytr, C=100.0).predict_proba(Xte)[:, 1]
                    elif v == "genes_no_class_weight":
                        s = _lr(Xtr, ytr, cw=None).predict_proba(Xte)[:, 1]
                    else:
                        s = LogisticRegression(penalty="l1", solver="liblinear", C=1.0, class_weight="balanced").fit(Xtr, ytr).predict_proba(Xte)[:, 1]
                except Exception:
                    continue
                a = acc[v].setdefault(key, ([], []))
                a[0].extend(y[te].values.tolist()); a[1].extend(s.tolist())
        for v in variants:
            for key, (yy, ss) in acc[v].items():
                if len(set(yy)) == 2:
                    m = binary_metrics(np.array(yy), np.array(ss))
                    rows.append({"species": sp, "drug": drug, "variant": v, "key": key, "n": m["n"], "balanced_accuracy": m["balanced_accuracy"], "auroc": m["auroc"], "vme": m["vme"], "me": m["me"]})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ 6. explanation fidelity
def explanation_fidelity(data, species=None, drugs=None, k=3):
    """Fit LR (balanced, C=1) and RF on ALL genomes of a cell; take the top-k families by |coefficient| / importance and ask how many are
    families the fixed rule table lists for this drug (features_v2.R0_RULES). precision@k = share of top-k that are expected;
    recall = share of the expected families PRESENT in the cell that appear in the top-k. Cells with no expected family present are NaN
    (for example fluoroquinolones: chromosomal mutations)."""
    import features_v2 as FV
    from sklearn.ensemble import RandomForestClassifier
    rows = []
    for sp, drug in data.cells(species, drugs):
        d, F = data.cell(sp, drug)
        y = d["y"].astype(int).values
        keep = F.columns[(F.values.sum(0) > 0)]
        if len(keep) == 0 or len(set(y)) < 2:
            continue
        X = F[keep].values.astype(float)
        expected = [f for f in FV.r0_families(drug) if f in keep]
        lr = _lr(X, y)
        imp = {"LR_L2": np.abs(lr.coef_[0])}
        rf = RandomForestClassifier(200, min_samples_leaf=2, n_jobs=-1, random_state=0, class_weight="balanced").fit(X, y)
        imp["RF"] = rf.feature_importances_
        for name, v in imp.items():
            top = [keep[i] for i in np.argsort(-v)[:k]]
            hit = [t for t in top if t in expected]
            rows.append({"species": sp, "drug": drug, "model": name, "top_k": ", ".join(top), "expected_present": ", ".join(expected),
                         "precision_at_k": (len(hit) / k) if expected else np.nan,
                         "precision_attainable": (len(hit) / min(k, len(expected))) if expected else np.nan,   # 1.0 = all attainable slots are expected families
                         "top1_expected": (top[0] in expected) if expected else np.nan,
                         "recall_expected": (len(hit) / len(expected)) if expected else np.nan})
    return pd.DataFrame(rows)
