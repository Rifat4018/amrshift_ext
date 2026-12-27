"""External evaluation (amendment 03): freeze final models on ALL BV-BRC rows of a cell, score external isolates once, tabulate.

Rules (see plan/AMENDMENT_03): no external row is used to fit, tune or choose anything; threshold 0.5 as in the benchmark;
a cell is evaluated only with >= MIN_N isolates and >= MIN_CLASS of each class; overlap with BV-BRC (in_bvbrc) is excluded.
"""
import json
import os

import joblib
import numpy as np
import pandas as pd

import config as cfg
import features_v2 as FV
import models as M
import runner as R
from metrics import binary_metrics
from pipeline import slug

MIN_N, MIN_CLASS = 100, 20
ML_KINDS = ["LR_L2", "RF", "XGB"]


def freeze_cell(data, sp, drug, out_dir, kinds=None):
    """Fit the final models of one cell on every BV-BRC row of the cell. Returns the joblib path and a dict of hashes."""
    kinds = kinds or [k for k in ML_KINDS if k in M.available_ml()]
    d, F = data.cell(sp, drug)
    y = d["y"].astype(int).values
    keep = list(F.columns[(F.sum(axis=0) > 0).values])
    X = F[keep].values.astype(np.float32)
    groups = data.cl.loc[d.index, f"cl_{cfg.MID_T}"].values
    pack = {"species": sp, "drug": drug, "columns": keep, "n_train": int(len(y)), "prevalence": float(y.mean()), "models": {}}
    for k in kinds:
        for sd in R.seeds_for(k):
            pack["models"][(k, int(sd))] = M.fit_model(k, sd, X, y, groups)
    pack["knn_X"] = X.astype(bool)
    pack["knn_y"] = y
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"final__{slug(sp)}__{slug(drug)}.joblib")
    joblib.dump(pack, path, compress=3)
    return path


def _align(F_ext, ids, cols):
    X = F_ext.reindex(ids)
    miss = [c for c in cols if c not in X.columns]
    for c in miss:
        X[c] = 0
    return X[cols].fillna(0).values.astype(np.float32), miss


def score_cell(pack, F_ext, ids):
    """Scores of every frozen model plus R0_rules, K0_nn and the ensemble for the given external isolate ids."""
    cols = pack["columns"]
    X, miss = _align(F_ext, ids, cols)
    out = {}
    per_kind = {}
    for (k, sd), m in pack["models"].items():
        per_kind.setdefault(k, []).append(m.predict_proba(X)[:, 1])
    for k, v in per_kind.items():
        out[k] = np.mean(v, axis=0)
    if per_kind:
        out["ENS_mean"] = np.mean([out[k] for k in per_kind], axis=0)
    fam = [f for f in FV.r0_families(pack["drug"]) if f in set(cols)]
    out["R0_rules"] = X[:, [cols.index(f) for f in fam]].any(axis=1).astype(float) if fam else np.zeros(len(ids))
    from sklearn.neighbors import NearestNeighbors
    if pack["knn_X"].shape[1] and len(pack["knn_y"]):
        nn = NearestNeighbors(n_neighbors=min(5, len(pack["knn_y"])), metric="jaccard", algorithm="brute").fit(pack["knn_X"])
        _, nb = nn.kneighbors(X.astype(bool))
        out["K0_nn"] = pack["knn_y"][nb].mean(axis=1).astype(float)
    return pd.DataFrame(out, index=pd.Index(ids, name="id")), miss


def boot_ci(y, s, n_boot=500, seed=0):
    rng = np.random.RandomState(seed)
    y, s = np.asarray(y), np.asarray(s)
    ba, au = [], []
    for _ in range(n_boot):
        i = rng.randint(0, len(y), len(y))
        if len(np.unique(y[i])) < 2:
            continue
        m = binary_metrics(y[i], s[i])
        ba.append(m["balanced_accuracy"]); au.append(m["auroc"])
    q = lambda a: (float(np.nanpercentile(a, 2.5)), float(np.nanpercentile(a, 97.5))) if len(a) else (np.nan, np.nan)
    return q(ba), q(au)


def evaluate(scores, labels, min_n=MIN_N, min_class=MIN_CLASS, n_boot=500, exclude_overlap=True, group_col=None):
    """scores: dict {(species, drug): DataFrame indexed by id with one column per model}; labels: external label table.
    One row per cell x model (x group value when group_col is given, e.g. 'year_band'). Cells that fail the floor are listed with a reason."""
    rows = []
    L = labels.copy()
    if exclude_overlap:
        if "in_bvbrc" not in L or L["in_bvbrc"].isna().all():
            raise RuntimeError("overlap with BV-BRC is unknown for this table (no BioSample ids): refusing to evaluate it as external; use exclude_overlap=False only for a source whose overlap is declared unknown in the report")
        L = L[~L["in_bvbrc"].fillna(False).astype(bool)]
    for (sp, drug), g in L.groupby(["species", "drug"]):
        S = scores.get((sp, drug))
        if S is None:
            continue
        for gv, gg in ([(None, g)] if group_col is None else g.groupby(group_col)):
            gg = gg[gg["id"].isin(S.index)].drop_duplicates("id")
            n1, n0 = int(gg.y.sum()), int((1 - gg.y).sum())
            ok = len(gg) >= min_n and min(n1, n0) >= min_class
            base = {"species": sp, "drug": drug, "group": gv, "n": int(len(gg)), "n_resistant": n1, "n_susceptible": n0, "prevalence": float(gg.y.mean()) if len(gg) else np.nan}
            if not ok:
                rows.append({**base, "model": "-", "evaluated": False, "reason": f"floor not met (n>={min_n}, each class>={min_class})"})
                continue
            for mdl in S.columns:
                s = S.loc[gg["id"], mdl].values
                m = binary_metrics(gg.y.values, s)
                (bl, bh), (al, ah) = boot_ci(gg.y.values, s, n_boot)
                rows.append({**base, "model": mdl, "evaluated": True, "reason": "", "balanced_accuracy": m["balanced_accuracy"], "ba_lo": bl, "ba_hi": bh,
                             "auroc": m["auroc"], "auroc_lo": al, "auroc_hi": ah, "mcc": m["mcc"], "sensitivity": m["sensitivity"],
                             "specificity": m["specificity"], "vme": m["vme"], "me": m["me"]})
    return pd.DataFrame(rows)


def internal_vs_external(ext, internal, keys=("S0", "S1@0.97", "S2", "S3")):
    """ext: evaluate() output; internal: metrics_by_cell_model_protocol_v2.csv. One row per cell x model with internal BA by key and the external BA."""
    e = ext[ext.evaluated == True][["species", "drug", "model", "n", "prevalence", "balanced_accuracy", "ba_lo", "ba_hi", "auroc", "vme", "me"]]
    e = e.rename(columns={"balanced_accuracy": "ba_external", "auroc": "auroc_external", "n": "n_external", "prevalence": "prevalence_external"})
    piv = internal[internal.key.isin(keys)].pivot_table(index=["species", "drug", "model"], columns="key", values="balanced_accuracy").add_prefix("ba_internal_").reset_index()
    j = e.merge(piv, on=["species", "drug", "model"], how="left")
    if "ba_internal_S0" in j:
        j["gap_vs_S0"] = j["ba_internal_S0"] - j["ba_external"]
    if "ba_internal_S2" in j:
        j["gap_vs_S2"] = j["ba_internal_S2"] - j["ba_external"]
    return j


def year_band(y):
    y = pd.to_numeric(y, errors="coerce")
    return pd.cut(y, [0, 2015, 2019, 2100], labels=["<=2015", "2016-2019", ">=2020"]).astype(object).where(y.notna(), "unknown")


def smoke_external(data):
    """SYNTHETIC stand-in for notebooks 25-27 / 30-31 in the offline dry run only: the benchmark's own rows under new ids."""
    lab = data.lab.drop_duplicates(["species", "drug", "genome_id"])
    L = pd.DataFrame({"id": "X" + lab["genome_id"].astype(str).values, "species": lab["species"].values, "drug": lab["drug"].values,
                      "y": lab["y"].astype(int).values, "year": lab["year"].values, "country": lab["country"].values, "source": "smoke", "in_bvbrc": False})
    F = data.feats.copy(); F.index = "X" + F.index.astype(str); F.index.name = "id"
    pairs = pd.DataFrame({"genome_id": lab["genome_id"].astype(str).values, "id": "X" + lab["genome_id"].astype(str).values}).drop_duplicates("genome_id")
    return L, F, pairs
