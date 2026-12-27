"""Paths, table I/O (sharded by species), frozen-artifact registry, stage manifests."""
import glob
import importlib
import os

import numpy as np
import pandas as pd

import config as cfg
from rp_utils import read_json, sha256_file, sha256_obj, utcnow, write_json

FROZEN_STEMS = ("labels_v1", "clusters_v1", "features_genes_v1", "features_v2", "gene_drug_map_v1", "splits_v1")


def slug(s):
    return "".join(c if c.isalnum() else "_" for c in str(s).lower()).strip("_")


def paths():
    R = cfg.ROOT
    p = {k: os.path.join(R, k) for k in ("configs", "logs", "results", "figures", "tables", "manifests", "literature",
                                         "audit", "splits", "paper", "data")}
    p["preds"] = os.path.join(R, "results", "preds")
    p["preds_v2"] = os.path.join(R, "results", "preds_v2")      # feature set v2 (canonical acquired determinants), see features_v2.py
    p["root"] = R
    return p


def _has_pyarrow():
    try:
        importlib.import_module("pyarrow")
        return True
    except Exception:
        return False


# ------------------------------------------------------------------ tables
def save_table(df, stem, sub="data"):
    d = os.path.join(cfg.ROOT, sub)
    os.makedirs(d, exist_ok=True)
    if _has_pyarrow():
        p = os.path.join(d, stem + ".parquet")
        df.to_parquet(p, index=False)
        other = os.path.join(d, stem + ".csv.gz")
    else:
        p = os.path.join(d, stem + ".csv.gz")
        df.to_csv(p, index=False)
        other = os.path.join(d, stem + ".parquet")
    if os.path.exists(other):
        os.remove(other)                     # never keep two formats of one table
    return p


def _find(stem, sub):
    d = os.path.join(cfg.ROOT, sub)
    for ext in (".parquet", ".csv.gz", ".csv"):
        p = os.path.join(d, stem + ext)
        if os.path.exists(p):
            return p
    return None


def table_exists(stem, sub="data"):
    return _find(stem, sub) is not None


def _read(p):
    if p.endswith(".parquet"):
        df = pd.read_parquet(p)
    else:
        # genome ids such as "562.10" must stay text (float parsing would turn them into 562.1)
        df = pd.read_csv(p, dtype={"genome_id": str})
    if "genome_id" in df.columns:
        df["genome_id"] = df["genome_id"].astype(str)
    return df


def load_table(stem, sub="data"):
    p = _find(stem, sub)
    if p is None:
        raise FileNotFoundError(f"{stem} not found in {os.path.join(cfg.ROOT, sub)}")
    return _read(p)


def shard_stems(stem, sub="data"):
    d = os.path.join(cfg.ROOT, sub)
    out = set()
    for f in glob.glob(os.path.join(d, stem + "__*")) + glob.glob(os.path.join(d, stem + ".*")):
        b = os.path.basename(f)
        for ext in (".parquet", ".csv.gz", ".csv"):
            if b.endswith(ext):
                out.add(b[: -len(ext)])
    return sorted(out)


def load_shards(stem, sub="data"):
    """Concatenate `stem` and every `stem__<species>` found (outputs of several accounts are merged by restore_previous)."""
    st = shard_stems(stem, sub)
    if not st:
        raise FileNotFoundError(f"no table named {stem} or {stem}__* in {os.path.join(cfg.ROOT, sub)}")
    return pd.concat([load_table(s, sub) for s in st], ignore_index=True)


# ------------------------------------------------------------------ frozen artifacts
def _frozen_files():
    out = []
    for sub in ("data", "splits"):
        for stem in FROZEN_STEMS:
            for s in shard_stems(stem, sub):
                p = _find(s, sub)
                if p:
                    out.append(p)
    return sorted(set(out))


def freeze():
    """Record sha256 of every frozen artifact in manifests/frozen_configs.json (that file name is merged by restore_previous).
    An artifact already recorded with a different hash raises: frozen artifacts are written once and never regenerated."""
    fp = os.path.join(cfg.ROOT, "manifests", "frozen_configs.json")
    rec = read_json(fp, {}) or {}
    n_new = 0
    for p in _frozen_files():
        rel = os.path.relpath(p, cfg.ROOT)
        h = sha256_file(p)
        if rel in rec and rec[rel] != h:
            raise RuntimeError(f"frozen artifact changed: {rel}")
        if rel not in rec:
            rec[rel] = h
            n_new += 1
    write_json(fp, rec)
    return n_new, len(rec)


def verify_frozen():
    fp = os.path.join(cfg.ROOT, "manifests", "frozen_configs.json")
    rec = read_json(fp, None)
    if not rec:
        raise RuntimeError("no frozen_configs.json: run notebook 06 (freeze splits) and attach its output")
    bad = []
    for rel, h in rec.items():
        p = os.path.join(cfg.ROOT, rel)
        if not os.path.exists(p):
            bad.append((rel, "missing"))
        elif sha256_file(p) != h:
            bad.append((rel, "hash differs"))
    if bad:
        raise RuntimeError(f"frozen artifacts failed verification: {bad}")
    return len(rec)


# ------------------------------------------------------------------ stage manifests
def _pk():
    v = {}
    for m in ("numpy", "pandas", "sklearn", "scipy", "lightgbm", "xgboost", "statsmodels", "sourmash", "pyarrow"):
        try:
            v[m] = importlib.import_module(m).__version__
        except Exception:
            v[m] = None
    return v


def write_stage(nid, ok, notes=None, config=None, subs=("data", "audit", "splits", "tables", "figures", "literature")):
    """manifests/<nid>_status.json (PASS/FAIL) and manifests/<nid>_manifest.json (files, rows, sha256, packages, config hash)."""
    files = []
    for sub in subs:
        d = os.path.join(cfg.ROOT, sub)
        if not os.path.isdir(d):
            continue
        for fn in sorted(os.listdir(d)):
            p = os.path.join(d, fn)
            if not os.path.isfile(p):
                continue
            rec = {"file": f"{sub}/{fn}", "bytes": os.path.getsize(p), "sha256": sha256_file(p)}
            try:
                if fn.endswith(".parquet"):
                    rec["rows"] = int(len(pd.read_parquet(p)))
                elif fn.endswith(".csv.gz") or fn.endswith(".csv"):
                    rec["rows"] = int(len(pd.read_csv(p)))
            except Exception:
                pass
            files.append(rec)
    n_preds = len(glob.glob(os.path.join(paths()["preds"], "*.npz")))
    write_json(os.path.join(cfg.ROOT, "manifests", f"{nid}_status.json"),
               {"notebook": nid, "status": "PASS" if ok else "FAIL", "notes": notes or [], "utc": utcnow(), "smoke": cfg.SMOKE})
    write_json(os.path.join(cfg.ROOT, "manifests", f"{nid}_manifest.json"),
               {"notebook": nid, "files": files, "n_prediction_cells": n_preds, "packages": _pk(),
                "config": config or {}, "config_hash": sha256_obj(config or {})[:16], "utc": utcnow(), "smoke": cfg.SMOKE})
    return files
