"""Run one (species x drug cell, model, seed) job over ALL its frozen splits and store per-isolate predictions.
Everything is resumable: a finished job is one .npz file on disk and is never recomputed.

Baselines
  R0_drug / R0_class : Resistant if any gene annotated for that drug (class) is present
  K0_cluster         : training resistance rate of the test genome's lineage cluster (global rate if unseen)
  K0_nn              : mean label of the 5 nearest training genomes (Jaccard on gene presence)
"""
import json
import os
import time

import numpy as np
import pandas as pd

import config as cfg
import models as M
import pipeline as PL
from metrics import PRED_COLS, check_pred_schema
from pipeline import slug
from splits import SplitStore

BASE_KINDS = ["R0_drug", "R0_class", "K0_cluster", "K0_nn"]          # feature set v1 (raw BV-BRC columns); R0 here is known to be degenerate
BASE_KINDS_V2 = ["R0_rules", "K0_cluster", "K0_nn"]                   # feature set v2 (canonical acquired determinants)
DETERMINISTIC = set(BASE_KINDS) | set(BASE_KINDS_V2) | M.DETERMINISTIC_ML


def all_kinds():
    return BASE_KINDS + M.available_ml()


def seeds_for(kind):
    return (cfg.SEEDS[0],) if kind in DETERMINISTIC else tuple(cfg.SEEDS)


class Data:
    def __init__(self, feature_set="v1"):
        assert feature_set in ("v1", "v2"), feature_set
        self.feature_set = feature_set
        self.lab = PL.load_shards("labels_v1")
        cl = PL.load_shards("clusters_v1")
        self.cl = cl.set_index("genome_id")
        f = PL.load_shards("features_genes_v1" if feature_set == "v1" else "features_v2").drop(columns=["species"], errors="ignore").drop_duplicates("genome_id")
        f = f.set_index("genome_id")
        self.feats = f.fillna(0).astype(np.uint8)
        try:
            self.gmap = PL.load_shards("gene_drug_map_v1")
        except FileNotFoundError:
            self.gmap = pd.DataFrame(columns=["gene", "drug", "antibiotic_class"])
        self.store = SplitStore(PL.load_table("splits_v1", "splits"))
        self._cache = {}

    def cells(self, species=None, drugs=None):
        for sp, drug in self.store.cells():
            if species and sp not in species:
                continue
            if drugs and drug not in drugs:
                continue
            yield sp, drug

    def cell(self, sp, drug):
        """(labels indexed by genome_id, feature matrix aligned to it)."""
        k = (sp, drug)
        if k not in self._cache:
            d = self.lab[(self.lab.species == sp) & (self.lab.drug == drug)].drop_duplicates("genome_id").set_index("genome_id")
            F = self.feats.reindex(d.index).fillna(0).astype(np.uint8)
            self._cache = {k: (d, F)}          # keep one cell in memory
        return self._cache[k]

    def drug_genes(self, drug, columns):
        m = self.gmap
        if m.empty:
            return [], []
        g_drug = set(m.loc[m["drug"] == drug, "gene"])
        classes = set(m.loc[m["drug"] == drug, "antibiotic_class"].dropna())
        g_class = set(m.loc[m["antibiotic_class"].isin(classes), "gene"]) if classes else set()
        cols = set(columns)
        return sorted(g_drug & cols), sorted((g_class | g_drug) & cols)


def cell_path(out_dir, sp, drug, kind, seed):
    return os.path.join(out_dir, f"{slug(sp)}__{slug(drug)}__{kind}__s{seed}.npz")


def _score(kind, seed, data, d, F, cols, tr, te, drug):
    ytr = d.loc[tr, "y"].values
    if kind == "R0_rules":                     # literature-style rule: any acquired determinant known for this drug present
        import features_v2 as FV
        fam = [f for f in FV.r0_families(drug) if f in set(cols)]
        if not fam:
            return np.zeros(len(te))
        return F.loc[te, fam].values.any(axis=1).astype(float)
    if kind.startswith("R0"):
        genes = data.drug_genes(drug, cols)[0 if kind == "R0_drug" else 1]
        if not genes:
            return np.zeros(len(te))
        return F.loc[te, genes].values.any(axis=1).astype(float)
    if kind == "K0_cluster":
        rate = d.loc[tr, "y"].groupby(data.cl.loc[tr, f"cl_{cfg.MID_T}"].values).mean()
        return data.cl.loc[te, f"cl_{cfg.MID_T}"].map(rate).fillna(ytr.mean()).values.astype(float)
    if kind == "K0_nn":
        from sklearn.neighbors import NearestNeighbors
        Xtr, Xte = F.loc[tr].values.astype(bool), F.loc[te].values.astype(bool)
        if Xtr.shape[1] == 0:
            return np.full(len(te), ytr.mean())
        nn = NearestNeighbors(n_neighbors=min(5, len(tr)), metric="jaccard", algorithm="brute").fit(Xtr)
        _, nb = nn.kneighbors(Xte)
        return ytr[nb].mean(axis=1)
    # learners: restrict to features seen in the training fold (fit inside the fold)
    Ftr = F.loc[tr]
    keep = Ftr.columns[(Ftr.sum(axis=0) > 0).values]
    if len(keep) == 0:
        return np.full(len(te), ytr.mean())
    groups = data.cl.loc[tr, f"cl_{cfg.MID_T}"].values
    return M.fit_predict(kind, seed, Ftr[keep].values.astype(np.float32), ytr, groups, F.loc[te, keep].values.astype(np.float32))


def run_cell(sp, drug, kind, seed, data, out_dir, protocols=None, resume=True):
    path = cell_path(out_dir, sp, drug, kind, seed)
    if resume and os.path.exists(path):
        return path
    d, F = data.cell(sp, drug)
    cols = list(F.columns)
    ids, proto_l, sid_l, ys, ss = [], [], [], [], []
    for proto, sid, tr, te in data.store.iter_splits(sp, drug, protocols):
        s = np.clip(np.asarray(_score(kind, seed, data, d, F, cols, tr, te, drug), float), 0.0, 1.0)
        ids.append(te)
        proto_l.append(np.full(len(te), proto))
        sid_l.append(np.full(len(te), sid))
        ys.append(d.loc[te, "y"].values.astype(np.int8))
        ss.append(s.astype(np.float32))
    if not ids:
        return None
    tmp = path[:-4] + ".tmp.npz"
    np.savez_compressed(tmp, genome_id=np.concatenate(ids).astype(str), protocol=np.concatenate(proto_l), split_id=np.concatenate(sid_l),
                        y_true=np.concatenate(ys), y_score=np.concatenate(ss),
                        meta=np.array(json.dumps({"species": sp, "drug": drug, "kind": kind, "seed": int(seed), "n_rows": int(sum(len(i) for i in ids))})))
    os.replace(tmp, path)
    return path


def run_grid(data, out_dir, kinds=None, species=None, drugs=None, protocols=None, time_budget_h=None, log=print):
    if protocols:      # a protocol subset must never write into the real prediction folder: finished-job skipping would then hide the missing protocols
        out_dir = str(out_dir).rstrip("/\\") + "_pilot"
        log(f"PILOT run (protocols={list(protocols)}): predictions go to {out_dir}, not to the main folder")
    os.makedirs(out_dir, exist_ok=True)
    kinds = kinds or all_kinds()
    t0, n, budget = time.time(), 0, (time_budget_h or cfg.TIME_BUDGET_H) * 3600
    for sp, drug in data.cells(species, drugs):
        for kind in kinds:
            for sd in seeds_for(kind):
                if os.path.exists(cell_path(out_dir, sp, drug, kind, sd)):
                    continue
                if time.time() - t0 > budget:
                    log("time budget reached; re-run to resume")
                    return n
                if run_cell(sp, drug, kind, sd, data, out_dir, protocols) is not None:
                    n += 1
        log(f"done {sp} / {drug}  ({n} jobs so far, {(time.time() - t0) / 60:.1f} min)")
    return n


def pending_jobs(data, out_dir, kinds=None, species=None, drugs=None):
    """(species, drug, kind, seed) jobs with no stored prediction file yet: 0 means the grid is complete."""
    kinds = kinds or all_kinds()
    return [(sp, d, k, sd) for sp, d in data.cells(species, drugs) for k in kinds for sd in seeds_for(k)
            if not os.path.exists(cell_path(out_dir, sp, d, k, sd))]


def collect_preds(out_dir, kinds=None):
    """All stored jobs as one frame with the PRED_COLS schema (y_pred = y_score >= 0.5)."""
    frames = []
    for fn in sorted(os.listdir(out_dir)):
        if not fn.endswith(".npz") or fn.endswith(".tmp.npz"):
            continue
        z = np.load(os.path.join(out_dir, fn), allow_pickle=False)
        meta = json.loads(str(z["meta"]))
        if kinds and meta["kind"] not in kinds:
            continue
        s = z["y_score"].astype(float)
        frames.append(pd.DataFrame({"genome_id": z["genome_id"], "species": meta["species"], "drug": meta["drug"], "protocol": z["protocol"],
                                    "split_id": z["split_id"], "model": meta["kind"], "seed": meta["seed"], "y_true": z["y_true"].astype(int),
                                    "y_score": s, "y_pred": (s >= 0.5).astype(int)}))
    if not frames:
        raise FileNotFoundError(f"no prediction jobs in {out_dir}")
    P = pd.concat(frames, ignore_index=True)[PRED_COLS]
    check_pred_schema(P)
    return P
