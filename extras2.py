"""Analyses of amendment 03 on BV-BRC data only: leave-one-BioProject-out (S5), rules versus ML per cell, threshold recalibration,
method/standard confound, annotation concordance and cross-annotation transfer. Feature set v2 throughout."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

import config as cfg
import features_v2 as FV
from metrics import binary_metrics
from pipeline import slug
from splits import ok_split

CELL = ["species", "drug"]


# ---------------------------------------------------------------- S5: BioProject-held-out splits
def bvbrc_bioprojects(ids, getter, chunk=200):
    from bvbrc import _chunks
    parts = [getter("genome", f'in(genome_id,({",".join(c)}))', select=["genome_id", "bioproject_accession", "biosample_accession"]) for c in _chunks([str(i) for i in ids], chunk)]
    g = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["genome_id", "bioproject_accession", "biosample_accession"])
    g["genome_id"] = g["genome_id"].astype(str)
    return g.drop_duplicates("genome_id")


def build_s5(lab, bp, min_n=None, min_frac=None, k=None):
    """lab: labels_v1; bp: genome_id -> bioproject_accession. Two protocols, same population per cell as S0-S4 (genomes with year and country):
    S5   leave-one-BioProject-out for BioProjects with >= max(min_n, min_frac*cell) labelled genomes
    S5g  grouped k-fold by BioProject (all genomes, BioProjects never split across folds)
    Returns (splits frame, skipped frame)."""
    from sklearn.model_selection import GroupKFold
    min_n, min_frac, k = min_n or cfg.S3_MIN_N, min_frac or cfg.S3_MIN_FRAC, k or cfg.N_FOLDS
    df = lab.merge(bp[["genome_id", "bioproject_accession"]], on="genome_id", how="left")
    if cfg.REQUIRE_TIME_GEO:
        df = df[df["year"].notna() & df["country"].notna()]
    df = df[df["bioproject_accession"].notna() & (df["bioproject_accession"].astype(str) != "")]
    out, skips = [], []
    for (sp, drug), d in df.groupby(["species", "drug"]):
        d = d.drop_duplicates("genome_id").reset_index(drop=True)

        def add(proto, sid, tr, te):
            if not ok_split(tr["y"].values, te["y"].values):
                skips.append({"species": sp, "drug": drug, "protocol": proto, "split_id": sid}); return
            r = pd.DataFrame({"protocol": proto, "split_id": sid, "genome_id": np.r_[tr["genome_id"].values, te["genome_id"].values],
                              "role": ["train"] * len(tr) + ["test"] * len(te)})
            r.insert(0, "drug", drug); r.insert(0, "species", sp); out.append(r)
        for b, n in d["bioproject_accession"].value_counts().items():
            if n >= max(min_n, min_frac * len(d)):
                add("S5", f"S5|{slug(b)}", d[d.bioproject_accession != b], d[d.bioproject_accession == b])
        g = d["bioproject_accession"].values
        if len(np.unique(g)) >= k:
            for f, (a, b) in enumerate(GroupKFold(k).split(d, d["y"].values, g)):
                add("S5g", f"S5g|f{f}", d.iloc[a], d.iloc[b])
    if not out:
        raise RuntimeError("no S5 split survived the eligibility rules")
    return pd.concat(out, ignore_index=True), pd.DataFrame(skips, columns=["species", "drug", "protocol", "split_id"])


def verify_s5(s5, lab, bp):
    d = lab.merge(bp[["genome_id", "bioproject_accession"]], on="genome_id", how="left").drop_duplicates(["species", "drug", "genome_id"]).set_index(["species", "drug", "genome_id"]).sort_index()
    n = 0
    for (sp, drug, proto, sid), g in s5.groupby(["species", "drug", "protocol", "split_id"], sort=False):
        c = d.loc[(sp, drug)]
        tr, te = g.loc[g.role == "train", "genome_id"].values, g.loc[g.role == "test", "genome_id"].values
        assert len(tr) and len(te) and not set(tr) & set(te), sid
        assert not set(c.loc[tr, "bioproject_accession"]) & set(c.loc[te, "bioproject_accession"]), f"BioProject on both sides: {sid}"
        n += 1
    return n


# ---------------------------------------------------------------- rules versus ML on rule-covered cells
def rule_covered(data, species=None):
    """Cells where R0_rules has at least one applicable family with a non-zero column. FQ cells without acquired determinants are False."""
    rows = []
    for sp, drug in data.cells(species):
        d, F = data.cell(sp, drug)
        fam = [f for f in FV.r0_families(drug) if f in F.columns and F[f].sum() > 0]
        rows.append({"species": sp, "drug": drug, "n_rule_families_present": len(fam), "rule_covered": len(fam) > 0})
    return pd.DataFrame(rows)


def paired_bootstrap(P, cl, model_a, model_b, key, n_boot=None, seed=0):
    """Cluster bootstrap of BA(model_a) - BA(model_b) at one protocol key, per cell. P with `key`; scores averaged over seeds."""
    from rstats import _wmetrics
    n_boot = n_boot or cfg.BOOTSTRAP_B
    col = f"cl_{cfg.MID_T}"
    rng, rows = np.random.RandomState(seed), []
    for (sp, drug), g in P[(P.key == key) & P.model.isin([model_a, model_b])].groupby(CELL):
        a = g[g.model == model_a].groupby("genome_id").agg(y=("y_true", "first"), s=("y_score", "mean"))
        b = g[g.model == model_b].groupby("genome_id").agg(y=("y_true", "first"), s=("y_score", "mean"))
        ids = a.index.intersection(b.index)
        if len(ids) < 50:
            continue
        a, b = a.loc[ids], b.loc[ids]
        cluster = pd.Index(ids).map(cl[col]).values
        uc, inv = np.unique(cluster, return_inverse=True)
        if len(uc) < cfg.MIN_BOOT_CELL_CLUSTERS:
            continue
        d0 = _wmetrics(a.y.values, a.s.values, np.ones(len(a)))[0] - _wmetrics(b.y.values, b.s.values, np.ones(len(b)))[0]
        bs = []
        for _ in range(n_boot):
            cnt = np.bincount(rng.randint(0, len(uc), len(uc)), minlength=len(uc)).astype(float)[inv]
            bs.append(_wmetrics(a.y.values, a.s.values, cnt)[0] - _wmetrics(b.y.values, b.s.values, cnt)[0])
        rows.append({"species": sp, "drug": drug, "key": key, "model_a": model_a, "model_b": model_b, "diff_ba": d0,
                     "lo": float(np.nanpercentile(bs, 2.5)), "hi": float(np.nanpercentile(bs, 97.5)), "n": int(len(ids))})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- threshold recalibration under time shift
def _best_thr(y, s):
    cand = np.unique(np.r_[0.5, np.quantile(s, np.linspace(0.02, 0.98, 49))])
    best, bt = -1, 0.5
    for t in cand:
        b = binary_metrics(y, s, thr=t)["balanced_accuracy"]
        if b > best:
            best, bt = b, t
    return float(bt), float(best)


def recalibration_s2(data, species=None, drugs=None):
    """For each S2 origin Y: fit LR_L2 (C=1, balanced) on training rows with year < Y, pick the threshold on rows with year == Y
    (the last training year, no test labels), evaluate on the S2 test rows at 0.5, at that threshold, and at the oracle threshold
    (chosen on the test rows: an upper bound, not a method). Tests whether a threshold or prevalence shift explains part of the gap."""
    rows = []
    for sp, drug in data.cells(species, drugs):
        d, F = data.cell(sp, drug)
        for proto, sid, tr, te in data.store.iter_splits(sp, drug, ["S2"]):
            tr, te = np.asarray(tr), np.asarray(te)
            Y = int(d.loc[tr, "year"].max())
            fit = tr[(d.loc[tr, "year"] < Y).values]
            val = tr[(d.loc[tr, "year"] == Y).values]
            if len(fit) < 100 or len(val) < 30 or d.loc[val, "y"].nunique() < 2 or d.loc[fit, "y"].nunique() < 2 or d.loc[te, "y"].nunique() < 2:
                continue
            keep = F.loc[fit].columns[(F.loc[fit].sum(axis=0) > 0).values]
            if len(keep) == 0:
                continue
            m = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced").fit(F.loc[fit, keep].values, d.loc[fit, "y"].values.astype(int))
            sv, st = m.predict_proba(F.loc[val, keep].values)[:, 1], m.predict_proba(F.loc[te, keep].values)[:, 1]
            yv, yt = d.loc[val, "y"].values.astype(int), d.loc[te, "y"].values.astype(int)
            t_star, _ = _best_thr(yv, sv)
            t_orc, ba_orc = _best_thr(yt, st)
            rows.append({"species": sp, "drug": drug, "split_id": sid, "origin_year": Y, "n_fit": len(fit), "n_val": len(val), "n_test": len(te),
                         "thr_selected": t_star, "thr_oracle": t_orc, "prev_val": float(yv.mean()), "prev_test": float(yt.mean()),
                         "ba_at_0.5": binary_metrics(yt, st)["balanced_accuracy"], "ba_at_selected": binary_metrics(yt, st, thr=t_star)["balanced_accuracy"],
                         "ba_oracle_threshold": ba_orc, "auroc": binary_metrics(yt, st)["auroc"]})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- method / standard confound
def method_confound(data, P, models=("LR_L2", "RF", "XGB", "R0_rules"), protocol="S2"):
    """Balanced accuracy of the S2 test rows stratified by laboratory typing method, and the same S2 score restricted to the dominant
    method of each cell's test rows (time gap with method held fixed). Also the method mix by year."""
    lab = data.lab.drop_duplicates(["species", "drug", "genome_id"])
    col = "laboratory_typing_method"
    if col not in lab.columns:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    j = P[(P.protocol == protocol) & P.model.isin(models)].groupby(CELL + ["model", "genome_id"], as_index=False).agg(y_true=("y_true", "first"), y_score=("y_score", "mean"))
    j = j.merge(lab[CELL + ["genome_id", col, "year"]], on=CELL + ["genome_id"], how="left")
    j[col] = j[col].fillna("unknown")
    rows = []
    for (sp, drug, mdl), g in j.groupby(CELL + ["model"]):
        dom = g[col].value_counts().index[0]
        def ba(x):
            return binary_metrics(x.y_true, x.y_score)["balanced_accuracy"] if x.y_true.nunique() == 2 and len(x) >= 30 else np.nan
        rows.append({"species": sp, "drug": drug, "model": mdl, "n": len(g), "ba_all": ba(g), "dominant_method": dom, "share_dominant": float((g[col] == dom).mean()),
                     "ba_dominant_only": ba(g[g[col] == dom]), "n_methods": int(g[col].nunique())})
    strata = []
    for (sp, drug, mdl, m), g in j.groupby(CELL + ["model", col]):
        if len(g) >= 30 and g.y_true.nunique() == 2:
            strata.append({"species": sp, "drug": drug, "model": mdl, "method": m, "n": len(g), "prevalence": float(g.y_true.mean()),
                           "balanced_accuracy": binary_metrics(g.y_true, g.y_score)["balanced_accuracy"], "median_year": float(g.year.median())})
    mix = lab.dropna(subset=["year"]).assign(year=lambda x: x.year.astype(int)).groupby(CELL + ["year", col]).size().rename("n").reset_index()
    return pd.DataFrame(rows), pd.DataFrame(strata), mix


# ---------------------------------------------------------------- annotation concordance and cross-annotation transfer
def concordance(F_bv, F_ext, pairs, species_of):
    """F_bv: BV-BRC v2 families indexed by genome_id; F_ext: external families indexed by id; pairs: DataFrame genome_id, id (same isolate).
    One row per species x family: isolates, prevalence in each annotation, agreement, Cohen kappa, only-BV-BRC, only-external."""
    rows = []
    p = pairs.drop_duplicates("genome_id")
    p = p[p.genome_id.isin(F_bv.index) & p.id.isin(F_ext.index)]
    for sp in sorted(set(species_of.get(g) for g in p.genome_id) - {None}):
        pp = p[[species_of.get(g) == sp for g in p.genome_id]]
        if len(pp) < 20:
            continue
        A, B = F_bv.loc[pp.genome_id], F_ext.loc[pp.id]
        for fam in sorted(set(A.columns) | set(B.columns)):
            a = A[fam].values.astype(int) if fam in A else np.zeros(len(pp), int)
            b = B[fam].values.astype(int) if fam in B else np.zeros(len(pp), int)
            po = float((a == b).mean()); pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
            rows.append({"species": sp, "family": fam, "n": len(pp), "prev_bvbrc": float(a.mean()), "prev_external": float(b.mean()), "agreement": po,
                         "kappa": (po - pe) / (1 - pe) if pe < 1 else np.nan, "only_bvbrc": int(((a == 1) & (b == 0)).sum()), "only_external": int(((a == 0) & (b == 1)).sum())})
    return pd.DataFrame(rows)


def cross_annotation(data, F_ext, pairs, species=None, drugs=None, k=5, min_n=100):
    """On isolates present in both sources (BV-BRC labels): LR_L2 trained on annotation A and tested on annotation B, 5-fold grouped by lineage.
    Reports BA/AUROC for BV->BV, BV->EXT, EXT->BV, EXT->EXT; the drop BV->EXT versus BV->BV isolates annotation shift from biology."""
    from sklearn.model_selection import GroupKFold
    p = pairs.drop_duplicates("genome_id").set_index("genome_id")["id"]
    rows = []
    for sp, drug in data.cells(species, drugs):
        d, F = data.cell(sp, drug)
        idx = [g for g in d.index if g in p.index and p[g] in F_ext.index]
        if len(idx) < min_n:
            continue
        y = d.loc[idx, "y"].astype(int).values
        if min(y.sum(), (1 - y).sum()) < 20:
            continue
        cols = [c for c in F.columns if c in F_ext.columns]
        if not cols:
            continue
        XB = F.loc[idx, cols].values.astype(float)
        XE = F_ext.loc[[p[g] for g in idx], cols].fillna(0).values.astype(float)
        grp = data.cl.loc[idx, f"cl_{cfg.MID_T}"].values
        if len(np.unique(grp)) < k:
            continue
        sc = {c: (np.zeros(len(idx)), np.zeros(len(idx))) for c in ["BV>BV", "BV>EXT", "EXT>BV", "EXT>EXT"]}
        for a, b in GroupKFold(k).split(XB, y, grp):
            if len(np.unique(y[a])) < 2:
                continue
            mb = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced").fit(XB[a], y[a])
            me = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced").fit(XE[a], y[a])
            sc["BV>BV"][0][b], sc["BV>EXT"][0][b] = mb.predict_proba(XB[b])[:, 1], mb.predict_proba(XE[b])[:, 1]
            sc["EXT>BV"][0][b], sc["EXT>EXT"][0][b] = me.predict_proba(XB[b])[:, 1], me.predict_proba(XE[b])[:, 1]
        for name, (s, _) in sc.items():
            m = binary_metrics(y, s)
            rows.append({"species": sp, "drug": drug, "direction": name, "n": len(idx), "prevalence": float(y.mean()), "balanced_accuracy": m["balanced_accuracy"], "auroc": m["auroc"]})
    return pd.DataFrame(rows)
