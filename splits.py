"""Frozen split protocols and leakage guards.

S0 random stratified | S1 lineage-held-out at every ANI threshold | S2 time-forward (rolling origins) |
S2c S2 with train genomes in test-side near-clone clusters removed | S3 leave-one-country-out |
S4 lineage + time (train genomes in test-side clusters removed, at S4_THRESHOLDS).
All protocols of one species x drug cell use the same population of genomes.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, StratifiedKFold

import config as cfg
from pipeline import slug

PROTOCOLS = ["S0", "S1", "S2", "S2c", "S3", "S4"]


def proto_key(proto, split_id):
    """S1/S4 are reported per cluster threshold; the other protocols are one key each."""
    if proto in ("S1", "S4"):
        return f"{proto}@{split_id.split('|t')[1].split('|')[0]}"
    return proto


def ok_split(ytr, yte):
    return (min((ytr == 1).sum(), (ytr == 0).sum()) >= cfg.MIN_TRAIN_PER_CLASS and
            min((yte == 1).sum(), (yte == 0).sum()) >= cfg.MIN_TEST_PER_CLASS)


def origins(d):
    ys = np.sort(d["year"].dropna().unique())
    cand = []
    for Y in ys[:-1]:
        tr, te = d[d["year"] <= Y], d[d["year"] > Y]
        if len(tr) >= cfg.S2_MIN_TRAIN and len(te) >= cfg.S2_MIN_TEST and ok_split(tr["y"].values, te["y"].values):
            cand.append(int(Y))
    if len(cand) > cfg.MAX_ORIGINS:
        cand = [cand[i] for i in np.linspace(0, len(cand) - 1, cfg.MAX_ORIGINS).round().astype(int)]
    return sorted(set(cand))


def build_cell(d):
    """d: one species x drug, columns genome_id, y, year, country, cl_<t>. Returns (list of frames, list of skipped (protocol, split_id))."""
    recs, skipped = [], []

    def add(proto, sid, tr, te):
        if not ok_split(tr["y"].values, te["y"].values):
            skipped.append((proto, sid))
            return
        recs.append(pd.DataFrame({"protocol": proto, "split_id": sid,
                                  "genome_id": np.r_[tr["genome_id"].values, te["genome_id"].values],
                                  "role": ["train"] * len(tr) + ["test"] * len(te)}))
    y = d["y"].values
    if min(y.sum(), (1 - y).sum()) >= cfg.N_FOLDS:
        for f, (a, b) in enumerate(StratifiedKFold(cfg.N_FOLDS, shuffle=True, random_state=cfg.SPLIT_SEED).split(d, y)):
            add("S0", f"S0|f{f}", d.iloc[a], d.iloc[b])
    for t in cfg.ANI_THRESHOLDS:
        g = d[f"cl_{t}"].values
        if len(np.unique(g)) >= cfg.N_FOLDS:
            for f, (a, b) in enumerate(GroupKFold(cfg.N_FOLDS).split(d, y, g)):
                add("S1", f"S1|t{t}|f{f}", d.iloc[a], d.iloc[b])
    t_d = d[d["year"].notna()]
    for Y in origins(t_d):
        tr, te = t_d[t_d["year"] <= Y], t_d[t_d["year"] > Y]
        add("S2", f"S2|Y{Y}", tr, te)
        near = set(te[f"cl_{cfg.FINE_T}"])
        add("S2c", f"S2c|Y{Y}", tr[~tr[f"cl_{cfg.FINE_T}"].isin(near)], te)
        for t in cfg.S4_THRESHOLDS:
            held = set(te[f"cl_{t}"])
            add("S4", f"S4|Y{Y}|t{t}", tr[~tr[f"cl_{t}"].isin(held)], te)
    c_d = d[d["country"].notna() & (d["country"].astype(str) != "")]
    for c, n in c_d["country"].value_counts().items():
        if n >= max(cfg.S3_MIN_N, cfg.S3_MIN_FRAC * len(c_d)):
            add("S3", f"S3|{slug(c)}", c_d[c_d["country"] != c], c_d[c_d["country"] == c])
    return recs, skipped


def freeze_splits(lab, cl):
    """lab: labels_v1; cl: clusters_v1. Returns (splits frame, skipped frame)."""
    cl_cols = [c for c in cl.columns if c.startswith("cl_")]
    df = lab.merge(cl[["genome_id"] + cl_cols], on="genome_id", how="left")
    assert not df[cl_cols].isna().any().any(), "genomes without a cluster assignment"
    if cfg.REQUIRE_TIME_GEO:
        df = df[df["year"].notna() & df["country"].notna()]
    out, skips = [], []
    for (sp, drug), d in df.groupby(["species", "drug"]):
        recs, skipped = build_cell(d.reset_index(drop=True))
        skips += [{"species": sp, "drug": drug, "protocol": p, "split_id": s} for p, s in skipped]
        for r in recs:
            r.insert(0, "drug", drug)
            r.insert(0, "species", sp)
            out.append(r)
    if not out:
        raise RuntimeError("no split survived the eligibility rules")
    return pd.concat(out, ignore_index=True), pd.DataFrame(skips, columns=["species", "drug", "protocol", "split_id"])


def verify_leakage(sp_df, lab, cl):
    """Raises AssertionError on any leak. Checks genome overlap, cluster overlap (S1, S4, S2c), time order (S2, S2c, S4),
    country exclusivity (S3) and that every protocol of a cell uses genomes of that cell's population."""
    df = lab.merge(cl, on=["genome_id", "species"], how="left") if "species" in cl.columns else lab.merge(cl, on="genome_id", how="left")
    df = df.drop_duplicates(["species", "drug", "genome_id"]).set_index(["species", "drug", "genome_id"]).sort_index()
    n = 0
    for (sp, drug, proto, sid), g in sp_df.groupby(["species", "drug", "protocol", "split_id"], sort=False):
        c = df.loc[(sp, drug)]
        tr, te = g.loc[g.role == "train", "genome_id"].values, g.loc[g.role == "test", "genome_id"].values
        assert len(tr) and len(te), f"empty side in {sid}"
        assert not set(tr) & set(te), f"genome in both train and test: {sid}"
        assert set(tr) | set(te) <= set(c.index), f"genome outside its cell: {sid}"
        if cfg.REQUIRE_TIME_GEO:
            assert c.loc[list(set(tr) | set(te)), ["year", "country"]].notna().all().all(), f"genome without year/country: {sid}"
        if proto in ("S1", "S4"):
            t = sid.split("|t")[1].split("|")[0]
            assert not set(c.loc[tr, f"cl_{t}"]) & set(c.loc[te, f"cl_{t}"]), f"cluster on both sides: {sid}"
        if proto == "S2c":
            assert not set(c.loc[tr, f"cl_{cfg.FINE_T}"]) & set(c.loc[te, f"cl_{cfg.FINE_T}"]), f"near-clone on both sides: {sid}"
        if proto in ("S2", "S2c", "S4"):
            Y = int(sid.split("|Y")[1].split("|")[0])
            assert c.loc[tr, "year"].max() <= Y < c.loc[te, "year"].min(), f"time order violated: {sid}"
        if proto == "S3":
            cte, ctr = set(c.loc[te, "country"]), set(c.loc[tr, "country"])
            assert len(cte) == 1 and not cte & ctr, f"country leak: {sid}"
        n += 1
    return n


def diagnostics(sp_df, lab, cl):
    df = lab.merge(cl[["genome_id"] + [c for c in cl.columns if c.startswith("cl_")]], on="genome_id", how="left")
    df = df.drop_duplicates(["species", "drug", "genome_id"]).set_index(["species", "drug", "genome_id"]).sort_index()
    rows = []
    for (sp, drug, proto, sid), g in sp_df.groupby(["species", "drug", "protocol", "split_id"], sort=False):
        c = df.loc[(sp, drug)]
        tr, te = g.loc[g.role == "train", "genome_id"].values, g.loc[g.role == "test", "genome_id"].values
        rows.append({"species": sp, "drug": drug, "protocol": proto, "split_id": sid, "n_train": len(tr), "n_test": len(te),
                     "prev_train": c.loc[tr, "y"].mean(), "prev_test": c.loc[te, "y"].mean(),
                     "test_year_min": c.loc[te, "year"].min(), "test_year_max": c.loc[te, "year"].max(),
                     "test_n_countries": c.loc[te, "country"].nunique(), "test_n_clusters_mid": c.loc[te, f"cl_{cfg.MID_T}"].nunique()})
    return pd.DataFrame(rows)


class SplitStore:
    def __init__(self, sp_df):
        sp_df = sp_df.copy()
        sp_df["genome_id"] = sp_df["genome_id"].astype(str)
        self.by_cell = {k: g for k, g in sp_df.groupby(["species", "drug"], sort=False)}

    def cells(self):
        return list(self.by_cell)

    def iter_splits(self, sp, drug, protocols=None):
        g = self.by_cell.get((sp, drug))
        if g is None:
            return
        if protocols:
            g = g[g["protocol"].isin(protocols)]
        for (proto, sid), s in g.groupby(["protocol", "split_id"], sort=False):
            yield proto, sid, s.loc[s.role == "train", "genome_id"].values, s.loc[s.role == "test", "genome_id"].values
