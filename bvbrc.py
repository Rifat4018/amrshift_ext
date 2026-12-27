"""BV-BRC access (count audit, labels, resistance-gene features) and lineage construction (sketch / MLST / distance).

Every function that talks to the API takes a `getter` so tests can inject a fake. Endpoint and field names are from memory and
UNVERIFIED: notebook 02 prints the real schemas first.
"""
import time

import numpy as np
import pandas as pd

import config as cfg
import pipeline as PL
from pipeline import slug
from rp_utils import utcnow, write_json

LABEL_COLS = ["genome_id", "species", "drug", "y", "year", "country", "mlst", "laboratory_typing_method",
              "testing_standard", "testing_standard_year"]


# ====================================================================== API
def api_get(endpoint, rql, select=None, page=25000, max_rows=None, sleep=0.2, retries=3, timeout=120):
    import requests
    rows, off = [], 0
    sel = f"&select({','.join(select)})" if select else ""
    while True:
        url = f"{cfg.BVBRC_API}/{endpoint}/?{rql}{sel}&limit({page},{off})"
        for k in range(retries):
            try:
                r = requests.get(url, headers={"Accept": "application/json"}, timeout=timeout)
                r.raise_for_status()
                chunk = r.json()
                break
            except Exception:
                if k == retries - 1:
                    raise
                time.sleep(2 ** k)
        rows.extend(chunk)
        if len(chunk) < page or (max_rows and len(rows) >= max_rows):
            break
        off += page
        time.sleep(sleep)
    return pd.DataFrame(rows)


def _pick(df, cands, what, required=True):
    for c in cands:
        if c in df.columns:
            return c
    if required:
        raise KeyError(f"no column for {what}; columns present: {list(df.columns)}")
    return None


def _chunks(seq, n):
    for i in range(0, len(seq), n):
        yield seq[i:i + n]


# ====================================================================== notebook 02: count audit
def audit_species(sp, pattern, getter=api_get):
    """Apply the inclusion rules to one species. Returns (labels_df or None, log dict). Every number comes from the response."""
    log = {"species": sp}
    amr = getter("genome_amr", f"eq(genome_name,{pattern})")
    log["raw_rows"] = int(len(amr))
    if amr.empty:
        return None, log
    log["genome_amr_columns"] = list(amr.columns)
    miss = [c for c in ("genome_id", "antibiotic", "resistant_phenotype") if c not in amr.columns]
    if miss:
        raise KeyError(f"genome_amr lacks {miss}; columns: {list(amr.columns)}")
    log["phenotype_values_raw"] = amr["resistant_phenotype"].value_counts(dropna=False).to_dict()
    if "evidence" in amr.columns:
        log["evidence_values_raw"] = amr["evidence"].value_counts(dropna=False).to_dict()
    amr["genome_id"] = amr["genome_id"].astype(str)
    ids = amr["genome_id"].unique().tolist()
    gen = pd.concat([getter("genome", f"in(genome_id,({','.join(c)}))") for c in _chunks(ids, 300)], ignore_index=True)
    log["genome_columns"] = list(gen.columns)
    gen["genome_id"] = gen["genome_id"].astype(str)
    qc = _pick(gen, ["genome_quality"], "genome quality")
    yc = _pick(gen, cfg.YEAR_CANDIDATES, "collection year", required=False)
    cc = _pick(gen, cfg.COUNTRY_CANDIDATES, "country", required=False)
    log["year_column"], log["country_column"] = yc, cc
    if yc is None or cc is None:
        log["WARNING"] = (f"no {'collection-year' if yc is None else ''}{' / ' if yc is None and cc is None else ''}{'country' if cc is None else ''} column found among "
                          f"{cfg.YEAR_CANDIDATES if yc is None else ''}{cfg.COUNTRY_CANDIDATES if cc is None else ''}; columns present: {list(gen.columns)}. "
                          "The time / geography protocols are impossible without it. Send me this message.")
        print("!! WARNING:", log["WARNING"])
    keep = ["genome_id", qc] + [c for c in (yc, cc, "mlst") if c and c in gen.columns]
    df = amr.merge(gen[keep].drop_duplicates("genome_id"), on="genome_id", how="left")

    if "evidence" in df.columns:
        df = df[df["evidence"].astype(str).str.lower().str.contains("laboratory")]
    log["after_lab_evidence"] = int(len(df))
    df = df.copy()
    df["phen"] = df["resistant_phenotype"].astype(str).str.strip().str.capitalize()
    log["intermediate_rows"] = int((df["phen"] == "Intermediate").sum())
    df = df[df["phen"].isin(["Resistant", "Susceptible"])]
    log["after_RS_only"] = int(len(df))
    df = df[df[qc].astype(str).str.lower() == "good"]
    log["after_quality_good"] = int(len(df))
    df["y"] = (df["phen"] == "Resistant").astype(int)
    df["drug"] = df["antibiotic"].astype(str).str.lower().str.strip()
    nun = df.groupby(["genome_id", "drug"])["y"].transform("nunique")
    log["conflicting_rows_dropped"] = int((nun > 1).sum())
    df = df[nun == 1].drop_duplicates(["genome_id", "drug"])
    log["after_dedup"] = int(len(df))
    df["species"] = sp
    if yc:
        raw_y = df[yc].astype(str).str.extract(r"((?:19|20)\d{2})")[0] if "date" in yc else df[yc]
        df["year"] = pd.to_numeric(raw_y, errors="coerce")
    else:
        df["year"] = np.nan
    df["country"] = df[cc].astype("object") if cc else None
    for c in LABEL_COLS:
        if c not in df.columns:
            df[c] = np.nan
    df["has_time_geo"] = df["year"].notna() & df["country"].notna() & (df["country"].astype(str).str.strip() != "")
    log["with_year_and_country"] = int(df["has_time_geo"].sum())
    return df[LABEL_COLS + ["has_time_geo"]].reset_index(drop=True), log


def drug_table(df):
    """Per-drug counts on the population the protocols will use (genomes with year and country when REQUIRE_TIME_GEO)."""
    d = df[df["has_time_geo"]] if cfg.REQUIRE_TIME_GEO else df
    if d.empty:
        return pd.DataFrame(columns=["n", "n_res", "minor_frac", "passes"])
    g = d.groupby("drug").agg(n=("y", "size"), n_res=("y", "sum"), n_years=("year", "nunique"), year_min=("year", "min"),
                              year_max=("year", "max"), n_countries=("country", "nunique"))
    g["n_countries_ge100"] = d.groupby("drug")["country"].apply(lambda s: int((s.value_counts() >= 100).sum()))
    g["minor_frac"] = np.minimum(g["n_res"], g["n"] - g["n_res"]) / g["n"]
    g["passes"] = (g["n"] >= cfg.MIN_N) & (g["minor_frac"] >= cfg.MIN_MINOR_FRAC)
    g["time_flag_ok"] = g["n_years"] >= cfg.MIN_YEAR_SPAN
    g["geo_flag_ok"] = g["n_countries_ge100"] >= cfg.MIN_COUNTRIES_100
    return g.sort_values("n", ascending=False)


def summarize_species(sp, df, log):
    cell = drug_table(df)
    ok = cell[cell["passes"]] if len(cell) else cell
    return {"log": log, "drugs_passing": ok.index.tolist(), "n_drugs_passing": int(len(ok)),
            "drugs_passing_with_time_flag": int(ok["time_flag_ok"].sum()) if len(ok) else 0,
            "drugs_passing_with_geo_flag": int(ok["geo_flag_ok"].sum()) if len(ok) else 0,
            "go": bool(len(ok) >= cfg.MIN_DRUGS)}, cell


def run_audit(species=None, getter=api_get):
    """Query, filter, count, write audit/*.csv, data/audit_labels_raw__<species>, audit/go_no_go.json."""
    P = PL.paths()
    species = species or list(cfg.SPECIES)
    summary, notes = {}, []
    for sp in species:
        pat = cfg.SPECIES[sp]
        print(f"\n===== {sp} =====")
        df, log = audit_species(sp, pat, getter)
        if df is None or df.empty:
            notes.append(f"{sp}: no usable rows")
            summary[sp] = {"log": log, "drugs_passing": [], "n_drugs_passing": 0, "go": False}
            continue
        s, cell = summarize_species(sp, df, log)
        summary[sp] = s
        if log.get("WARNING"):
            notes.append(f"{sp}: {log['WARNING']}")
        print("genome_amr columns:", log.get("genome_amr_columns"))
        print("genome columns:", log.get("genome_columns"))
        print(pd.Series({k: v for k, v in log.items() if not isinstance(v, (list, dict))}).to_string())
        print("phenotype values (raw):", log.get("phenotype_values_raw"))
        print("evidence values (raw):", log.get("evidence_values_raw"))
        print(cell.head(25).to_string())
        PL.save_table(df, f"audit_labels_raw__{slug(sp)}")
        cell.to_csv(f"{P['audit']}/counts_{slug(sp)}_per_drug.csv")
        d = df[df.has_time_geo] if cfg.REQUIRE_TIME_GEO else df
        d.groupby(["drug", "y", "year"]).size().rename("n").reset_index().to_csv(f"{P['audit']}/counts_{slug(sp)}_by_year.csv", index=False)
        d.groupby(["drug", "y", "country"]).size().rename("n").reset_index().to_csv(f"{P['audit']}/counts_{slug(sp)}_by_country.csv", index=False)
        for c in ("laboratory_typing_method", "testing_standard", "testing_standard_year"):
            if d[c].notna().any():
                d.groupby(["drug", c]).size().rename("n").reset_index().to_csv(f"{P['audit']}/counts_{slug(sp)}_by_{c}.csv", index=False)
    out = {"utc": utcnow(), "thresholds": {"min_n": cfg.MIN_N, "min_minor_frac": cfg.MIN_MINOR_FRAC, "min_drugs": cfg.MIN_DRUGS,
                                           "require_time_geo": cfg.REQUIRE_TIME_GEO},
           "species": summary, "notes": notes}
    write_json(f"{P['audit']}/go_no_go.json", out)
    import pandas as _pd
    _pd.DataFrame([{"source": "BV-BRC genome_amr / genome / sp_gene", "url": "https://www.bv-brc.org", "accessed_utc": utcnow(),
                    "terms": "NOT CHECKED: read BV-BRC data-use and citation terms before publishing"}]
                  ).to_csv(f"{P['audit']}/data_provenance.csv", index=False)
    return out


def choose_selection(go, override=None):
    """{species: [drugs]} for every GO species, unless the notebook passes an explicit override (a written, logged decision)."""
    if override:
        return {k: list(v) for k, v in override.items()}
    return {sp: v["drugs_passing"] for sp, v in go["species"].items() if v.get("go")}


# ====================================================================== notebook 03: labels
def build_labels(selection, species=None):
    P = PL.paths()
    n_out, cleaning = {}, {}
    for sp, drugs in selection.items():
        if species and sp not in species:
            continue
        raw = PL.load_table(f"audit_labels_raw__{slug(sp)}")
        raw["drug"] = raw["drug"].astype(str).str.strip().str.lower().replace(cfg.DRUG_ALIASES)
        df = raw[raw["drug"].isin(drugs)].copy()
        n0 = len(df)
        if cfg.REQUIRE_TIME_GEO:
            df = df[df["has_time_geo"]]
        n1 = len(df)
        yr = pd.to_numeric(df["year"], errors="coerce")
        df = df[(yr >= cfg.YEAR_MIN) & (yr <= cfg.YEAR_MAX)].copy()
        df["year"] = pd.to_numeric(df["year"]).astype(int)
        n2_year = len(df)
        c = df["country"].astype(str).str.strip()
        al = {k.lower(): v for k, v in cfg.COUNTRY_ALIASES.items()}
        c = c.map(lambda x: al.get(x.lower(), x))
        bad_c = c.str.lower().isin(cfg.INVALID_COUNTRY) | c.str.fullmatch(r"\d+") | c.str.contains(r"[,/;]")   # multi-country strings are ambiguous
        n_bad_country = int(bad_c.sum())
        df = df[~bad_c.values].copy()
        df["country"] = c[~bad_c].values
        n2 = len(df)
        for col in LABEL_COLS:
            assert col in df.columns, col
        assert df["y"].isin([0, 1]).all() and not df["y"].isna().any(), "labels must be 0/1 without NaN"
        assert not df.duplicated(["genome_id", "drug"]).any(), "duplicate genome-drug pairs"
        PL.save_table(df[LABEL_COLS], f"labels_v1__{slug(sp)}")
        n_out[sp] = df.groupby("drug")["y"].agg(["size", "mean"]).round(3).to_dict("index")
        cc = df.drop_duplicates("genome_id")["country"].value_counts()
        cleaning[sp] = {"rows_selected_drugs": n0, "after_time_geo": n1, "after_year_range": n2_year, "after_country_clean": n2,
                        "dropped_invalid_year": n1 - n2_year, "dropped_invalid_country": n_bad_country, "n_countries": int(len(cc)), "countries": cc.to_dict()}
        print(f"{sp}: rows {n0} -> time/geo {n1} -> valid year {n2}; {len(cc)} country values. "
              f"CHECK for duplicates (e.g. USA / United States): {list(cc.index[:40])}")
    write_json(f"{P['configs']}/selection.json", selection)
    write_json(f"{P['audit']}/label_cleaning.json", cleaning)
    return n_out


# ====================================================================== notebook 04: resistance-gene features
def fetch_gene_features(ids, getter=api_get, chunk=200):
    parts = [getter("sp_gene", f'and(in(genome_id,({",".join(c)})),eq(property,"Antibiotic Resistance"))') for c in _chunks(list(ids), chunk)]
    sp = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    info = {"sp_gene_rows": int(len(sp)), "columns": list(sp.columns)}
    if sp.empty:
        return pd.DataFrame({"genome_id": list(ids)}), pd.DataFrame(columns=["gene", "drug", "antibiotic_class"]), info
    if "source" in sp.columns:
        info["source_values"] = sp["source"].value_counts(dropna=False).to_dict()
    sp["genome_id"] = sp["genome_id"].astype(str)

    def _clean(col):
        if col not in sp.columns:
            return pd.Series([None] * len(sp), index=sp.index, dtype=object)
        s = sp[col].astype(object).where(sp[col].notna(), None)
        return s.map(lambda v: None if v is None or str(v).strip() in ("", "nan", "None") else str(v).strip())

    # Feature name per ROW: gene, else source_id, else product. (Real data: ~47% of rows have an empty `gene`; naming
    # them all by the empty value would create one junk feature "nan" that is present in almost every genome.)
    parts = [_clean(c) for c in ("gene", "source_id", "product")]
    feat = parts[0]
    for p in parts[1:]:
        feat = feat.where(feat.notna(), p)
    info["rows_without_any_name_dropped"] = int(feat.isna().sum())
    info["rows_named_by"] = {"gene": int(parts[0].notna().sum()), "fallback": int((feat.notna() & parts[0].isna()).sum())}
    if feat.notna().sum() == 0:
        raise KeyError(f"sp_gene has no usable gene/source_id/product values: {list(sp.columns)}")
    sp["feat"] = feat
    sp = sp[sp["feat"].notna()].copy()
    pres = sp.assign(v=1).pivot_table(index="genome_id", columns="feat", values="v", aggfunc="max", fill_value=0)
    pres = pres.reindex([str(i) for i in ids], fill_value=0).astype(np.uint8)
    feats = pres.reset_index().rename(columns={"index": "genome_id"})
    feats.columns.name = None
    rows = []
    for ft, g in sp.groupby("feat"):          # union of drugs / classes over ALL rows of a feature, not the first row
        drugs = sorted({d for v in g.get("antibiotics", []) for d in _aslist(v)})
        cls = sorted({c for v in g.get("antibiotics_class", []) for c in _aslist(v)})
        for d in drugs or [None]:
            for c in cls or [None]:
                rows.append({"gene": ft, "drug": d, "antibiotic_class": c})
    gm = pd.DataFrame(rows).drop_duplicates() if rows else pd.DataFrame(columns=["gene", "drug", "antibiotic_class"])
    return feats, gm, info


def probe_gene_query(ids, getter=api_get, n=100):
    """Cheap check BEFORE the full fetch: does the sp_gene query return rows and the columns the code needs?"""
    sp = getter("sp_gene", f'and(in(genome_id,({",".join(list(ids)[:n])})),eq(property,"Antibiotic Resistance"))')
    print(f"PROBE sp_gene: {len(sp)} rows for the first {min(n, len(ids))} genomes; columns: {list(sp.columns)}")
    if sp.empty:
        raise RuntimeError("sp_gene probe returned no rows: the filter eq(property,\"Antibiotic Resistance\") or the endpoint is wrong. "
                           "Open one genome's specialty genes on the BV-BRC site, note the property/source values, and adjust fetch_gene_features. Nothing was fetched.")
    for col in ("property", "source", "gene", "antibiotics", "antibiotics_class"):
        if col in sp.columns:
            print(f"  {col}: {sp[col].astype(str).value_counts().head(5).to_dict()}")
    return sp


def _aslist(v):
    import re
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return []
    if isinstance(v, (list, tuple, np.ndarray)):
        return [str(x).strip().lower() for x in v if str(x).strip()]
    sv = str(v).strip()
    if sv.startswith("["):                                   # a stringified list, e.g. "['meropenem', 'imipenem']"
        import ast
        try:
            return [str(x).strip().lower() for x in ast.literal_eval(sv) if str(x).strip()]
        except (ValueError, SyntaxError):
            sv = sv.strip("[]")
    return [x.strip().strip("'\"").lower() for x in re.split(r"[;,]", sv) if x.strip().strip("'\"")]


def build_features(species=None, getter=api_get):
    P = PL.paths()
    cov = {}
    labs = PL.load_shards("labels_v1")
    probed = False
    for sp, sub in labs.groupby("species"):
        if species and sp not in species:
            continue
        ids = sub["genome_id"].astype(str).unique().tolist()
        if not probed:
            probe_gene_query(ids, getter)
            probed = True
        feats, gm, info = fetch_gene_features(ids, getter)
        zero = int((feats.drop(columns="genome_id").sum(axis=1) == 0).sum()) if feats.shape[1] > 1 else len(ids)
        print(f"{sp}: {len(ids)} genomes, {feats.shape[1] - 1} resistance features, genomes with zero annotated genes: {zero}")
        feats.insert(1, "species", sp)
        PL.save_table(feats, f"features_genes_v1__{slug(sp)}")
        PL.save_table(gm, f"gene_drug_map_v1__{slug(sp)}")
        cov[sp] = {"genomes": len(ids), "n_features": int(feats.shape[1] - 2), "zero_gene_genomes": zero, **info}
    cov["limitation"] = "specialty-gene presence misses chromosomal point mutations (e.g. fluoroquinolones)"
    write_json(f"{P['audit']}/feature_coverage.json", cov)
    return cov


# ====================================================================== notebook 05: lineage
def stream_sketch(gid, timeout=300):
    """Stream one genome FASTA into a scaled MinHash; the FASTA is never stored. Returns a sorted uint64 hash array."""
    import requests
    import sourmash
    mh = sourmash.MinHash(n=0, ksize=cfg.SKETCH_KSIZE, scaled=cfg.SKETCH_SCALED)
    url = f"{cfg.BVBRC_API}/genome_sequence/?eq(genome_id,{gid})&limit(25000)"
    with requests.get(url, headers={"Accept": "application/dna+fasta"}, stream=True, timeout=timeout) as r:
        r.raise_for_status()
        for line in r.iter_lines(decode_unicode=True):
            if line and not line.startswith(">"):
                mh.add_sequence(line.upper(), force=True)
    h = np.array(sorted(mh.hashes), dtype=np.uint64)
    if len(h) == 0:
        raise ValueError(f"empty sketch for {gid}")
    return h


def stream_smoke_test(ids, sketcher=stream_sketch, n=None):
    n = n or cfg.STREAM_SMOKE_N
    t0, ok = time.time(), 0
    for g in ids[:n]:
        try:
            sketcher(g)
            ok += 1
        except Exception as e:
            print("fail", g, repr(e)[:120])
    per = (time.time() - t0) / max(ok, 1)
    return {"tested": min(n, len(ids)), "ok": ok, "sec_per_genome": per, "projected_hours": per * len(ids) / 3600}


def sketch_species(ids, store_path, sketcher=stream_sketch, time_budget_h=None):
    """Resumable: sketches are pickled to store_path every 50 genomes. Returns (dict gid->hashes, complete)."""
    import os
    import pickle
    store = pickle.load(open(store_path, "rb")) if os.path.exists(store_path) else {}
    t0, n = time.time(), 0
    budget = (time_budget_h or cfg.TIME_BUDGET_H) * 3600
    for g in ids:
        if g in store:
            continue
        if time.time() - t0 > budget:
            break
        try:
            store[g] = sketcher(g)
        except Exception as e:
            print("sketch failed", g, repr(e)[:100])
            store[g] = None
        n += 1
        if n % 50 == 0:
            pickle.dump(store, open(store_path, "wb"))
    pickle.dump(store, open(store_path, "wb"))
    return store, all(g in store for g in ids)


def distance_from_hashes(hash_lists, k=None):
    """(1 - ANI) matrix from scaled-MinHash sets: Mash-style ANI = 1 + ln(2j/(1+j))/k, j = |A&B| / |A|B|. Sparse, vectorised."""
    from scipy import sparse
    k = k or cfg.SKETCH_KSIZE
    allh = np.concatenate(hash_lists)
    uniq, inv = np.unique(allh, return_inverse=True)
    indptr = np.r_[0, np.cumsum([len(h) for h in hash_lists])]
    A = sparse.csr_matrix((np.ones(len(inv), np.float32), inv, indptr), shape=(len(hash_lists), len(uniq)))
    inter = (A @ A.T).toarray()
    sz = np.asarray(A.sum(axis=1)).ravel()
    union = sz[:, None] + sz[None, :] - inter
    j = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        ani = np.where(j > 0, 1.0 + np.log(2 * j / (1 + j)) / k, 0.0)
    D = (1.0 - np.clip(ani, 0, 1)).astype(np.float32)
    np.fill_diagonal(D, 0.0)
    return D


def cluster_from_distance(D, thresholds=None):
    """Average-linkage hierarchical clustering on (1 - ANI); cut at 1 - t. Cuts of one dendrogram are nested by construction."""
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform
    thresholds = thresholds or cfg.ANI_THRESHOLDS
    Z = linkage(squareform(D, checks=False), method="average")
    return {t: fcluster(Z, t=1 - t, criterion="distance") for t in thresholds}


def cluster_from_mlst(mlst, thresholds=None):
    """Fallback: sequence type is the lineage group at every threshold (flat; no threshold sensitivity possible).
    Genomes without a sequence type share ONE 'unknown' group (conservative: they can never straddle a split)."""
    thresholds = thresholds or cfg.ANI_THRESHOLDS
    st = pd.Series(mlst).astype(object).where(pd.Series(mlst).notna(), "unknown").astype(str)
    st = st.replace({"": "unknown", "-": "unknown", "nan": "unknown", "None": "unknown"})
    codes = pd.factorize(st)[0] + 1
    return {t: codes for t in thresholds}


def fetch_cgmlst(ids, getter=api_get, chunk=200):
    """Precomputed cgMLST hierarchical-cluster levels from the genome table. Field names are discovered, not assumed:
    every column whose name contains 'cgmlst' and 'hc' + digits. Returns (frame genome_id + one column per level, coverage info)."""
    import re
    parts = [getter("genome", f'in(genome_id,({",".join(c)}))') for c in _chunks(list(ids), chunk)]
    g = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    cols = {}
    for c in g.columns:
        m = re.search(r"hc[_]?(\d+)", c.lower())
        if "cgmlst" in c.lower() and m:
            cols[int(m.group(1))] = c
    if not cols:
        raise RuntimeError(f"no cgMLST hierarchical-cluster fields in the genome table; columns seen: {sorted(g.columns)[:60]}. Use MODE='mlst' or 'sketch'.")
    g["genome_id"] = g["genome_id"].astype(str)
    out = g[["genome_id"] + [cols[k] for k in sorted(cols)]].drop_duplicates("genome_id")
    out.columns = ["genome_id"] + [f"hc{k}" for k in sorted(cols)]
    return out, {"levels_found": sorted(cols)}


def cluster_from_cgmlst(hc, ids, thresholds=None):
    """hc: frame from fetch_cgmlst. Each lineage threshold uses the nearest available HC level. Nesting is ENFORCED by
    construction: a cluster at a finer threshold is (cluster at the next coarser threshold, own HC value), so it can never span two
    coarser clusters. `violations` counts fine clusters that did span several coarse clusters in the raw data (real data had some:
    levels are not guaranteed nested, e.g. when a genome lacks a value at one level only). Missing values form an 'unknown' group."""
    thresholds = sorted(thresholds or cfg.ANI_THRESHOLDS, reverse=True)          # fine -> coarse
    avail = sorted(int(c[2:]) for c in hc.columns if c.startswith("hc"))
    hc = hc.set_index("genome_id").reindex([str(i) for i in ids])
    raw, used = {}, {}
    for t in thresholds:
        lvl = min(avail, key=lambda a: abs(a - cfg.CGMLST_TARGET_LEVELS[t]))
        v = hc[f"hc{lvl}"]
        raw[t] = v.astype(object).where(v.notna(), "unknown").astype(str).values
        used[t] = lvl
    cl, violations, prev = {}, {}, None
    for t in reversed(thresholds):                                               # coarse -> fine
        lab = raw[t] if prev is None else np.array([f"{p}|{r}" for p, r in zip(prev, raw[t])], dtype=object)
        if prev is not None:
            violations[t] = int((pd.DataFrame({"raw": raw[t], "coarse": prev}).groupby("raw")["coarse"].nunique() > 1).sum())
        cl[t] = pd.factorize(lab)[0] + 1
        prev = lab
    cover = float(min(hc[f"hc{used[t]}"].notna().mean() for t in thresholds))
    return cl, {"levels_used": used, "coverage": cover, "nesting_violations_repaired": violations}


def mlst_coverage(mlst):
    """Share of genomes with a usable sequence type."""
    s = pd.Series(mlst).astype(object)
    ok = s.notna() & ~s.astype(str).str.strip().isin(["", "-", "nan", "None"])
    return float(ok.mean())


def check_nested(cl_df, thresholds=None):
    thresholds = sorted(thresholds or cfg.ANI_THRESHOLDS, reverse=True)       # fine -> coarse
    for fine, coarse in zip(thresholds[:-1], thresholds[1:]):
        assert (cl_df.groupby(f"cl_{fine}")[f"cl_{coarse}"].nunique() == 1).all(), f"clusters at {fine} not nested in {coarse}"


def build_clusters(species=None, mode="sketch", distance_file=None, getter_sketcher=stream_sketch, force_mlst=False, getter=api_get):
    """mode: cgmlst (precomputed hierarchical clusters from the genome table; `getter` is the API getter) | sketch (stream + sketch) | mlst (fallback) | distance (precomputed npz with ids and D, used by tests and SMOKE)."""
    P = PL.paths()
    if mode not in ("auto", "cgmlst", "sketch", "mlst", "distance"):
        raise ValueError(f"unknown lineage mode {mode!r}")        # an unknown mode used to fall through silently to flat MLST
    labs = PL.load_shards("labels_v1").drop_duplicates("genome_id")
    report = {}
    for sp, sub in labs.groupby("species"):
        if species and sp not in species:
            continue
        sub = sub.reset_index(drop=True)
        ids = sub["genome_id"].astype(str).tolist()
        used = "cgmlst" if mode == "auto" else mode
        if mode == "distance":
            z = np.load(distance_file, allow_pickle=True)
            idx = pd.Index(list(z["ids"])).get_indexer(ids)
            assert (idx >= 0).all(), "distance file lacks some genomes"
            D = z["D"][np.ix_(idx, idx)]
            cl = cluster_from_distance(D)
        elif mode == "sketch":
            if getter_sketcher is stream_sketch:
                try:
                    import sourmash  # noqa: F401
                except ImportError:
                    raise RuntimeError("sourmash is not installed: run `!pip install -q sourmash` in a cell first (or use MODE = 'cgmlst' / 'mlst').")
            smoke = stream_smoke_test(ids, getter_sketcher)
            print(sp, "stream smoke test:", smoke)
            if smoke["ok"] < 0.9 * smoke["tested"] or smoke["projected_hours"] > cfg.STREAM_MAX_HOURS:
                raise RuntimeError(f"{sp}: streaming too slow or unreliable ({smoke}); re-run this notebook with MODE = 'mlst' and say so in the paper")
            store, done = sketch_species(ids, f"{P['data']}/sketches_{slug(sp)}.pkl", getter_sketcher)
            if not done:
                print(f"{sp}: sketching incomplete; run again to resume")
                continue
            bad = [g for g in ids if store[g] is None]
            assert not bad, f"{len(bad)} genomes failed to sketch, e.g. {bad[:3]}; drop them from labels or retry"
            D = distance_from_hashes([store[g] for g in ids])
            np.savez_compressed(f"{P['data']}/distance_{slug(sp)}.npz", ids=np.array(ids), D=D)
            cl = cluster_from_distance(D)
        elif mode in ("cgmlst", "auto"):
            hc, finfo = fetch_cgmlst(ids, getter)
            cl, cinfo = cluster_from_cgmlst(hc, ids)
            print(sp, "cgMLST:", finfo, cinfo)
            if cinfo["coverage"] < cfg.CGMLST_MIN_COVERAGE:
                if mode == "cgmlst":
                    raise RuntimeError(f"{sp}: only {cinfo['coverage']:.0%} of genomes have cgMLST clusters (< {cfg.CGMLST_MIN_COVERAGE:.0%}); use MODE='auto', 'mlst' or 'sketch'")
                mc = mlst_coverage(sub["mlst"])
                print(f"{sp}: cgMLST coverage {cinfo['coverage']:.0%} is below {cfg.CGMLST_MIN_COVERAGE:.0%}; MLST coverage {mc:.0%}")
                if mc < cfg.CGMLST_MIN_COVERAGE:
                    raise RuntimeError(f"{sp}: neither cgMLST ({cinfo['coverage']:.0%}) nor MLST ({mc:.0%}) covers {cfg.CGMLST_MIN_COVERAGE:.0%} of genomes; run this species alone (SPECIES = [...]) with MODE = 'sketch'")
                cl, used = cluster_from_mlst(sub["mlst"]), "mlst"
                cinfo = {**cinfo, "fallback": "mlst", "mlst_coverage": mc}
        else:
            cl = cluster_from_mlst(sub["mlst"])
        d = pd.DataFrame({"genome_id": ids, "species": sp})
        for t, lab in cl.items():
            d[f"cl_{t}"] = [f"{slug(sp)}:{t}:{c}" for c in lab]
        if used != "mlst":
            check_nested(d)
        assert d["genome_id"].is_unique
        PL.save_table(d, f"clusters_v1__{slug(sp)}")
        extra = {"cgmlst": {**finfo, **cinfo}} if mode in ("cgmlst", "auto") else {}
        report[sp] = {"method": used, **extra, "n_genomes": len(d), **{f"clusters_{t}": int(d[f"cl_{t}"].nunique()) for t in cfg.ANI_THRESHOLDS}}
        print(sp, report[sp])
    write_json(f"{P['audit']}/cluster_method.json", report)
    return report
