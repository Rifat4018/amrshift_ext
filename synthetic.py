"""SYNTHETIC data for dry runs and tests ONLY. Nothing produced from it is a result about any real organism.

Planted structure (so every stage has something real to detect):
  - lineages with their own gene repertoire and prevalence, nested into clades (for the distance matrix);
  - 'amp' and 'tet' resistance driven by annotated genes (determinants);
  - 'cipro' driven by a hidden point mutation that tracks lineage (gene features weak, lineage prior strong);
  - lineage prevalence changes over years, country-lineage association, and a testing-standard switch that flips some labels (label drift);
  - genome ids shaped like BV-BRC ids ("562.10" vs "562.1" must stay distinct strings);
  - a few genomes without year / country (they must be dropped by REQUIRE_TIME_GEO).
"""
import numpy as np
import pandas as pd

import bvbrc
import config as cfg
import pipeline as PL
from pipeline import slug

DRUGS = {"amp": ["blaTEM", "blaCTX", "blaSHV"], "tet": ["tetA", "tetB"], "cipro": ["qnrS", "aac6"]}
CLASS = {"amp": "beta-lactam", "tet": "tetracycline", "cipro": "fluoroquinolone"}
SP_ID = {"Escherichia coli": "562", "Klebsiella pneumoniae": "573"}


def make(n_per_species=1500, seed=3):
    rng = np.random.RandomState(seed)
    labels, feats, gmap, ids_l, dists = [], [], [], [], {}
    for sp, prefix in SP_ID.items():
        n_lin = 40
        lin = rng.choice(n_lin, n_per_species, p=rng.dirichlet(np.ones(n_lin) * 0.6))
        ids = [f"{prefix}.{i}" for i in range(n_per_species)]
        year = np.clip((2008 + rng.beta(2.5, 1.5, n_per_species) * 14 + (lin % 5) * 0.3).round(), 2008, 2022).astype(int)
        countries = np.array(["USA", "UK", "India", "Bangladesh", "Brazil", "Kenya"])
        c_pref = rng.dirichlet(np.ones(len(countries)) * 0.5, n_lin)
        country = np.array([rng.choice(countries, p=c_pref[l]) for l in lin], dtype=object)
        missing = rng.rand(n_per_species) < 0.04
        year_f = year.astype(float)
        year_f[missing] = np.nan
        country[missing & (rng.rand(n_per_species) < 0.5)] = None
        other = [f"{sp[:1]}_g{i}" for i in range(20)]
        allg = sorted({g for gs in DRUGS.values() for g in gs}) + other
        lin_gene = {l: rng.rand(len(allg)) < 0.15 for l in range(n_lin)}
        X = np.zeros((n_per_species, len(allg)), np.uint8)
        for i, l in enumerate(lin):
            X[i] = lin_gene[l] & (rng.rand(len(allg)) < 0.9)
        lin_rate = rng.beta(0.7, 0.7, n_lin)
        for gi in range(7):
            p = np.clip(lin_rate[lin] * 0.8 + 0.05, 0, 1)
            X[:, gi] = np.where(rng.rand(n_per_species) < 0.7, X[:, gi], (rng.rand(n_per_species) < p).astype(np.uint8))
        for gi, g in enumerate(allg):
            if g in ("qnrS", "aac6"):
                X[:, gi] = (rng.rand(n_per_species) < 0.12).astype(np.uint8)
        gcols = {g: X[:, i] for i, g in enumerate(allg)}
        mut = (rng.rand(n_per_species) < np.clip(lin_rate[lin] ** 2 * 1.2, 0, 1)).astype(int)
        std_year = np.where(year < 2015, 2012, 2018)
        for d, gs in DRUGS.items():
            if d == "cipro":
                y = np.where(rng.rand(n_per_species) < 0.9, mut, 1 - mut)
            else:
                has = np.max([gcols[g] for g in gs], axis=0)
                y = np.where(rng.rand(n_per_species) < 0.93, has, 1 - has)
                y = np.where((std_year == 2018) & (rng.rand(n_per_species) < 0.10), 1, y)
            keep = rng.rand(n_per_species) < 0.85
            labels.append(pd.DataFrame({
                "genome_id": np.array(ids)[keep], "species": sp, "drug": d, "y": y[keep].astype(int), "year": year_f[keep],
                "country": country[keep], "mlst": [f"ST{l}" for l in lin[keep]],
                "laboratory_typing_method": np.where(rng.rand(keep.sum()) < 0.7, "Broth dilution", "Disk diffusion"),
                "testing_standard": "CLSI", "testing_standard_year": std_year[keep].astype(float)}))
            for g in gs:
                gmap.append({"gene": g, "drug": d if d != "cipro" else "ciprofloxacin", "antibiotic_class": CLASS[d]})
        f = pd.DataFrame(gcols)
        f.insert(0, "species", sp)
        f.insert(0, "genome_id", ids)
        feats.append(f)
        clade = lin % 8
        D = np.full((n_per_species, n_per_species), 0.04, np.float32)
        D[clade[:, None] == clade[None, :]] = 0.012
        for l in range(n_lin):
            m = np.where(lin == l)[0]
            D[np.ix_(m, m)] = 0.0003
        D += rng.rand(*D.shape).astype(np.float32) * 0.0002
        D = (D + D.T) / 2
        np.fill_diagonal(D, 0)
        ids_l.append(ids)
        dists[sp] = D
    lab = pd.concat(labels, ignore_index=True)
    lab["has_time_geo"] = lab["year"].notna() & lab["country"].notna()
    fe = pd.concat(feats, ignore_index=True).fillna(0)
    for c in fe.columns[2:]:
        fe[c] = fe[c].astype(np.uint8)
    return lab, fe, pd.DataFrame(gmap).drop_duplicates(), ids_l, dists


def write_smoke_audit(n_per_species=700, seed=3):
    """Notebook 02 in SMOKE mode: write what the real audit would write (audit_labels_raw shards, go_no_go.json) plus a stash of
    features / gene map / distances that notebooks 04 and 05 pick up in SMOKE mode."""
    from rp_utils import utcnow, write_json
    P = PL.paths()
    lab, fe, gm, ids_l, dists = make(n_per_species, seed)
    summary = {}
    for sp, sub in lab.groupby("species"):
        PL.save_table(sub.reset_index(drop=True), f"audit_labels_raw__{slug(sp)}")
        s, cell = bvbrc.summarize_species(sp, sub.reset_index(drop=True), {"species": sp, "note": "SYNTHETIC"})
        summary[sp] = s
        cell.to_csv(f"{P['audit']}/counts_{slug(sp)}_per_drug.csv")
    write_json(f"{P['audit']}/go_no_go.json", {"utc": utcnow(), "synthetic": True, "species": summary,
                                              "thresholds": {"min_n": cfg.MIN_N, "min_minor_frac": cfg.MIN_MINOR_FRAC, "min_drugs": cfg.MIN_DRUGS}})
    PL.save_table(fe, "_smoke_features")
    PL.save_table(gm, "_smoke_gene_map")
    allids = sum(ids_l, [])
    D = np.full((len(allids), len(allids)), 0.2, np.float32)
    o = 0
    for sp, ids in zip(dists, ids_l):
        D[o:o + len(ids), o:o + len(ids)] = dists[sp]
        o += len(ids)
    np.savez_compressed(f"{P['data']}/_smoke_distance.npz", ids=np.array(allids), D=D)
    return summary


def write_smoke_features():
    fe, gm = PL.load_table("_smoke_features"), PL.load_table("_smoke_gene_map")
    labs = PL.load_shards("labels_v1")
    for sp, sub in labs.groupby("species"):
        ids = set(sub["genome_id"])
        PL.save_table(fe[fe["genome_id"].isin(ids)].reset_index(drop=True), f"features_genes_v1__{slug(sp)}")
        PL.save_table(gm, f"gene_drug_map_v1__{slug(sp)}")
    return len(fe)
