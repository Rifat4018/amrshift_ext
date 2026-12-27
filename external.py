"""External datasets (amendment 03): load, harmonise to the BV-BRC v2 feature families, and audit overlap. NO evaluation here.

Schemas of the EBI AMR Portal files and of the Liverpool tables are NOT known from here: column names are detected by
ordered regular expressions and printed; every detection can be overridden with a dict (`over`). Nothing in this module
trains or scores a model: it only produces labels + family features + a diagnostics report, so the later one-shot
evaluation (notebook 24) can be fixed in writing before anyone looks at external performance.
"""
import io
import re
import zipfile

import numpy as np
import pandas as pd

import features_v2 as FV

SPECIES_KEYS = {"Escherichia coli": r"escherichia coli|\be\.? coli", "Klebsiella pneumoniae": r"klebsiella pneumoniae",
                "Staphylococcus aureus": r"staphylococcus aureus", "Salmonella enterica": r"salmonella"}

# the 24 benchmark cells (species -> drugs), the same names as config / BV-BRC after DRUG_ALIASES
CELLS = {
    "Escherichia coli": ["amoxicillin/clavulanic acid", "ampicillin", "ceftazidime", "ciprofloxacin", "gentamicin", "trimethoprim/sulfamethoxazole"],
    "Klebsiella pneumoniae": ["ceftazidime", "ciprofloxacin", "gentamicin", "meropenem", "trimethoprim/sulfamethoxazole"],
    "Salmonella enterica": ["ampicillin", "ceftriaxone", "chloramphenicol", "ciprofloxacin", "streptomycin", "tetracycline", "trimethoprim/sulfamethoxazole"],
    "Staphylococcus aureus": ["cefoxitin", "ciprofloxacin", "clindamycin", "erythromycin", "gentamicin", "tetracycline"],
}

DRUG_SYNONYMS = {
    "trimethoprim-sulfamethoxazole": "trimethoprim/sulfamethoxazole", "trimethoprim_sulfamethoxazole": "trimethoprim/sulfamethoxazole",
    "trimethoprim/sulphamethoxazole": "trimethoprim/sulfamethoxazole", "sulfamethoxazole/trimethoprim": "trimethoprim/sulfamethoxazole",
    "co-trimoxazole": "trimethoprim/sulfamethoxazole", "cotrimoxazole": "trimethoprim/sulfamethoxazole", "sxt": "trimethoprim/sulfamethoxazole",
    "amoxicillin-clavulanic acid": "amoxicillin/clavulanic acid", "amoxicillin-clavulanate": "amoxicillin/clavulanic acid",
    "amoxicillin/clavulanate": "amoxicillin/clavulanic acid", "amoxicillin/clavulanic_acid": "amoxicillin/clavulanic acid",
    "amoxicillin clavulanic acid": "amoxicillin/clavulanic acid", "co-amoxiclav": "amoxicillin/clavulanic acid", "amc": "amoxicillin/clavulanic acid",
    "amoxicillin-clavulanic_acid": "amoxicillin/clavulanic acid",
    "ceftazidime": "ceftazidime", "caz": "ceftazidime", "cro": "ceftriaxone", "amp": "ampicillin", "cip": "ciprofloxacin", "gen": "gentamicin",
    "mem": "meropenem", "fox": "cefoxitin", "chl": "chloramphenicol", "tet": "tetracycline", "str": "streptomycin", "cli": "clindamycin", "ery": "erythromycin",
}
# Liverpool wide tables name drugs by WHO / EARS-Net three-letter codes (disk_AMC, mic_CAZ, ...)
LIV_CODES = {"AMP": "ampicillin", "AMC": "amoxicillin/clavulanic acid", "CAZ": "ceftazidime", "CIP": "ciprofloxacin", "GEN": "gentamicin",
             "SXT": "trimethoprim/sulfamethoxazole", "CRO": "ceftriaxone", "MEM": "meropenem"}
SIR = {"r": 1, "resistant": 1, "s": 0, "susceptible": 0, "susceptible-increased exposure": None, "i": None, "intermediate": None,
       "susceptible dose-dependent": None, "sdd": None, "non-susceptible": None, "nonsusceptible": None}


def norm_drug(s):
    t = str(s).strip().lower().replace("_", " ") if s is not None else ""
    t = re.sub(r"\s+", " ", t)
    return DRUG_SYNONYMS.get(t, DRUG_SYNONYMS.get(t.replace(" ", "-"), t))


def norm_species(s):
    t = str(s).strip().lower()
    for sp, rx in SPECIES_KEYS.items():
        if re.search(rx, t):
            return sp
    return None


def norm_sir(v):
    return SIR.get(str(v).strip().lower(), None)


def pick_col(df, patterns, over=None, key=None):
    """First column (in pattern order, then column order) whose lower-cased name matches; `over[key]` wins."""
    if over and key in over and over[key] in df.columns:
        return over[key]
    cols = list(df.columns)
    for rx in patterns:
        for c in cols:
            if re.search(rx, str(c).lower()):
                return c
    return None


def to_year(s):
    """4-digit year from ints ('2015'), dates ('2015-03-02', '03/2015') or free text; NaN if none."""
    return pd.to_numeric(s.astype(str).str.extract(r"((?:19|20)\d{2})")[0], errors="coerce")


def schema_report(df, name, max_cat=12):
    """Compact description of an unknown table: shape, dtype, fill, example values; low-cardinality columns list their top values."""
    rep = {"name": name, "rows": int(len(df)), "columns": {}}
    for c in df.columns:
        s = df[c]
        info = {"dtype": str(s.dtype), "filled": round(float(s.notna().mean()), 3)}
        try:
            nu = int(s.nunique(dropna=True))
            info["nunique"] = nu
            if nu <= max_cat:
                info["top"] = {str(k): int(v) for k, v in s.value_counts(dropna=True).head(max_cat).items()}
            else:
                info["examples"] = [str(x)[:60] for x in s.dropna().head(3).tolist()]
        except Exception:
            info["examples"] = [str(x)[:60] for x in s.head(3).tolist()]
        rep["columns"][str(c)] = info
    return rep


# ---------------------------------------------------------------------------------------------- EBI AMR Portal
PH_PAT = {
    "id": [r"biosample", r"^sample", r"assembly", r"genome", r"isolate", r"^id$"],
    "species": [r"^species$", r"species", r"organism", r"taxon"],
    "drug": [r"^antibiotic", r"antibiotic", r"drug", r"antimicrobial"],
    "pheno": [r"phenotype", r"interpret", r"resistance_phen", r"sir\b", r"^sir"],
    "year": [r"collection_year", r"year", r"collection_date", r"date"],
    "country": [r"^country", r"country", r"geo_loc", r"location"],
    "source": [r"^source", r"database", r"dataset", r"provenance", r"origin"],
    "method": [r"method", r"testing_standard", r"standard"],
}
GT_PAT = {
    "id": [r"biosample", r"^sample", r"assembly", r"genome", r"isolate", r"^id$"],
    "gene": [r"gene_symbol", r"element_symbol", r"symbol", r"^gene", r"gene", r"element_name", r"name"],
    "etype": [r"element_type", r"^type$", r"type"],
    "subtype": [r"element_subtype", r"subtype"],
    "method": [r"^method", r"method"],
}


def detect(df, pats, over=None):
    return {k: pick_col(df, v, over, k) for k, v in pats.items()}


def harmonise_ebi(phen, geno, over_ph=None, over_gt=None, keep_cells=True):
    """Return (labels, feats, report). labels: id, species, drug, y, year, country, source. feats: id + one 0/1 column per v2 family."""
    cp, cg = detect(phen, PH_PAT, over_ph), detect(geno, GT_PAT, over_gt)
    rep = {"phenotype_columns": cp, "genotype_columns": cg, "notes": []}
    need = [k for k in ("id", "species", "drug", "pheno") if cp[k] is None] + [f"gt_{k}" for k in ("id", "gene") if cg[k] is None]
    if need:
        rep["notes"].append(f"MISSING columns {need}: pass overrides (over_ph / over_gt) after reading the schema report")
        return pd.DataFrame(), pd.DataFrame(), rep
    L = pd.DataFrame({"id": phen[cp["id"]].astype(str), "species": phen[cp["species"]].map(norm_species),
                      "drug": phen[cp["drug"]].map(norm_drug), "y": phen[cp["pheno"]].map(norm_sir)})
    L["year"] = to_year(phen[cp["year"]]) if cp["year"] else np.nan
    L["country"] = phen[cp["country"]].astype(str).str.strip() if cp["country"] else ""
    L["source"] = phen[cp["source"]].astype(str) if cp["source"] else ""
    L["method"] = phen[cp["method"]].astype(str) if cp["method"] else ""
    n0 = len(L)
    L = L[L.species.notna()]
    rep["rows_phenotype"], rep["rows_four_species"] = int(n0), int(len(L))
    rep["phenotype_values_seen"] = phen[cp["pheno"]].astype(str).str.lower().value_counts().head(10).to_dict()
    L = L[L.y.isin([0, 1])].copy()
    L["y"] = L["y"].astype(int)
    rep["rows_after_SR_only"] = int(len(L))
    if keep_cells:
        L = L[[d in CELLS.get(s, []) for s, d in zip(L.species, L.drug)]]
    rep["rows_in_24_cells"] = int(len(L))
    # conflicting labels for the same isolate and drug are dropped (CABBAGE reports them too)
    g = L.groupby(["id", "drug"]).y.nunique()
    bad = set(g[g > 1].index)
    rep["conflicting_isolate_drug_pairs_dropped"] = int(len(bad))
    if bad:
        L = L[[(i, d) not in bad for i, d in zip(L.id, L.drug)]]
    L = L.drop_duplicates(["id", "drug"])
    # genotype -> v2 families (acquired AMR elements only; point mutations excluded: v2 does not model them)
    G = geno[[cg["id"], cg["gene"]] + [c for c in (cg["etype"], cg["subtype"], cg["method"]) if c]].copy()
    G.columns = ["id", "gene"] + [n for n, c in (("etype", cg["etype"]), ("subtype", cg["subtype"]), ("method", cg["method"])) if c]
    G["id"] = G["id"].astype(str)
    rep["genotype_all_columns"] = list(geno.columns)
    # EBI 'gene_symbol' is the assembly annotation's own name (bla_1, tetA_2, neo_1: unusable); 'amr_element_symbol' is the AMRFinderPlus symbol (tet(A), dfrA5, blaTEM-1)
    if "amr_element_symbol" in geno.columns and geno["amr_element_symbol"].notna().mean() > 0.9:
        G["gene"] = geno["amr_element_symbol"].values; rep["gene_source"] = "amr_element_symbol"
    else:
        rep["gene_source"] = str(cg["gene"])
    # gene symbol is sometimes empty ('None'); fall back to other name-like columns, in priority order
    alt = [c for c in geno.columns if c != cg["gene"] and re.search(r"symbol|gene|element_name|sequence_name|^name$", str(c), re.I) and geno[c].dtype == object][:4]
    bad = lambda v: v.isna() | v.astype(str).str.strip().str.lower().isin(["", "none", "nan", "na", "-"])
    rep["gene_symbol_missing_share"] = float(bad(G["gene"]).mean()); rep["gene_fallback_columns"] = alt
    for c in alt:
        m = bad(G["gene"]); G.loc[m, "gene"] = geno.loc[m.values, c].values
    rep["gene_symbol_missing_after_fallback"] = float(bad(G["gene"]).mean())
    rep["sample_rows_missing_gene"] = geno[bad(geno[cg["gene"]])].head(3).astype(str).to_dict("records")
    rep["genotype_rows"] = int(len(G))
    geno_ids = set(G["id"])
    n_before = L["id"].nunique()
    L = L[L["id"].isin(geno_ids)].copy()      # an isolate with no genotype rows has no genome here: not scored as 'no genes'
    rep["labelled_isolates_dropped_no_genotype_rows"] = int(n_before - L["id"].nunique())
    if "etype" in G:
        rep["genotype_element_types"] = G["etype"].astype(str).str.upper().value_counts().head(8).to_dict()
        G = G[G["etype"].astype(str).str.upper().str.contains("AMR|RESIST", na=False) | ~G["etype"].astype(str).str.upper().str.contains("STRESS|VIRULENCE|BIOCIDE|METAL", na=False)]
    if "method" in G:
        pm = G["method"].astype(str).str.upper().str.contains("POINT")
        rep["point_mutation_rows_dropped"] = int(pm.sum())
        G = G[~pm]
    if "subtype" in G:
        pm = G["subtype"].astype(str).str.upper().str.contains("POINT")
        rep["point_mutation_rows_dropped"] = rep.get("point_mutation_rows_dropped", 0) + int(pm.sum())
        G = G[~pm]
    _fam = lambda g: FV.canonical_family(g) or FV.canonical_family(re.sub(r"_\d+$", "", str(g)))
    G["family"] = G["gene"].map(_fam)
    rep["top_mapped_gene_symbols"] = G[G["family"].notna()]["gene"].astype(str).value_counts().head(25).to_dict()
    rep["genotype_rows_mapped_to_family"] = int(G["family"].notna().sum())
    unm = G[G["family"].isna() & ~bad(G["gene"])]["gene"].astype(str).value_counts().head(25)
    rep["top_unmapped_gene_symbols"] = unm.to_dict()
    G = G[G["family"].notna()]
    W = (G.assign(v=1).pivot_table(index="id", columns="family", values="v", aggfunc="max", fill_value=0).astype(np.uint8))
    ids = pd.Index(L["id"].unique())
    W = W.reindex(ids.union(W.index)).fillna(0).astype(np.uint8)       # isolates with a phenotype but no AMR element rows: all-zero (kept, counted)
    rep["isolates_with_label"] = int(len(ids))
    rep["labelled_isolates_without_any_family"] = int((W.reindex(ids).sum(axis=1) == 0).sum())
    rep["labelled_isolates_missing_from_genotype_table"] = int((~ids.isin(set(G["id"]))).sum())
    W = W.reindex(ids)
    F = W.reset_index().rename(columns={"index": "id"})
    return L.reset_index(drop=True), F, rep


# ---------------------------------------------------------------------------------------------- BV-BRC overlap
def bvbrc_biosamples(ids, getter, chunk=200):
    """genome_id -> biosample_accession for the genomes of the frozen BV-BRC benchmark (internet)."""
    from bvbrc import _chunks
    parts = [getter("genome", f'in(genome_id,({",".join(c)}))', select=["genome_id", "biosample_accession"]) for c in _chunks([str(i) for i in ids], chunk)]
    g = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["genome_id", "biosample_accession"])
    g["genome_id"] = g["genome_id"].astype(str)
    return g.drop_duplicates("genome_id")


def overlap_flag(ext_labels, bvbrc_bs, id_is_biosample=True):
    """Mark external rows whose BioSample is in the BV-BRC benchmark. If the external id is not a BioSample the flag is NaN."""
    s = set(bvbrc_bs["biosample_accession"].dropna().astype(str))
    out = ext_labels.copy()
    out["in_bvbrc"] = out["id"].astype(str).isin(s) if id_is_biosample else np.nan
    return out


def cell_counts(L):
    t = L.groupby(["species", "drug"]).agg(n=("y", "size"), prevalence=("y", "mean"), year_min=("year", "min"), year_max=("year", "max")).round(3)
    if "in_bvbrc" in L:
        t["n_new"] = L[~L["in_bvbrc"].astype(bool)].groupby(["species", "drug"]).size()
        t["n_new"] = t["n_new"].fillna(0).astype(int)
    return t.reset_index()


def family_coverage(F_ext, V2_train):
    """Share of BV-BRC training families that never occur in the external table, and vice versa."""
    a, b = set(c for c in F_ext.columns if c != "id"), set(V2_train.columns)
    return {"train_families": len(b), "external_families": len(a), "train_not_in_external": sorted(b - a), "external_not_in_train": sorted(a - b)}


# ---------------------------------------------------------------------------------------------- Liverpool E. coli
def _decode(b):
    for enc in ("utf-8", "latin-1"):
        try:
            return b.decode(enc)
        except UnicodeDecodeError:
            continue


def load_liverpool(tidy_path, annots_zip):
    """meta_data_tidy.txt (disk_* S/I/R, mic_* values) + annots.zip (one AMRFinderPlus TSV per strain). Labels: DISK S/I/R only (rule fixed here;
    MIC rows have no S/I/R and are not converted, to avoid choosing breakpoints after looking at results)."""
    t = pd.read_csv(io.StringIO(_decode(open(tidy_path, "rb").read())), sep=None, engine="python")
    rep = {"tidy_columns": list(t.columns)[:60], "rows": int(len(t))}
    idc = pick_col(t, [r"^genome_id$", r"genome_id", r"strain", r"isolate"])
    rows = []
    for c in t.columns:
        m = re.match(r"disk_([A-Za-z]{3})$", str(c))
        if m and m.group(1).upper() in LIV_CODES:
            d = LIV_CODES[m.group(1).upper()]
            for i, v in zip(t[idc].astype(str), t[c]):
                y = norm_sir(v)
                if y in (0, 1):
                    rows.append((i, "Escherichia coli", d, int(y)))
    L = pd.DataFrame(rows, columns=["id", "species", "drug", "y"])
    L["year"], L["country"], L["source"] = np.nan, "United Kingdom", "Liverpool"
    L = L[[d in CELLS["Escherichia coli"] for d in L.drug]]
    # annotations
    recs = []
    with zipfile.ZipFile(annots_zip) as z:
        names = [n for n in z.namelist() if n.lower().endswith((".tsv", ".txt", ".csv")) and not n.endswith("/") and "__MACOSX" not in n and not n.split("/")[-1].startswith("._")]
        rep["annot_files"] = len(names); rep["annot_example"] = names[:3]
        for n in names:
            a = pd.read_csv(io.StringIO(_decode(z.read(n))), sep="\t")
            a.columns = [str(c).strip() for c in a.columns]
            sid = re.sub(r"\.(tsv|txt|csv)$", "", n.split("/")[-1], flags=re.I)
            sid = re.sub(r"[_\-.]?(annots?|amrfinder\w*)$", "", sid, flags=re.I)
            gc = pick_col(a, [r"gene symbol", r"element symbol", r"gene_symbol", r"symbol", r"gene", r"name"])
            tc = pick_col(a, [r"element type", r"^type"])
            mc = pick_col(a, [r"^method", r"method"])
            if gc is None:
                continue
            b = a.copy()
            if tc:
                b = b[b[tc].astype(str).str.upper().str.contains("AMR") | ~b[tc].astype(str).str.upper().str.contains("STRESS|VIRULENCE")]
            if mc:
                b = b[~b[mc].astype(str).str.upper().str.contains("POINT")]
            for g in b[gc].astype(str):
                recs.append((sid, g, FV.canonical_family(g)))
            recs.append((sid, "__present__", "__present__"))
    R = pd.DataFrame(recs, columns=["id", "gene", "family"])
    present = set(R.loc[R.family == "__present__", "id"])
    rep["strains_with_annotation_file"] = len(present)
    rep["top_unmapped_gene_symbols"] = R[(R.family.isna())]["gene"].value_counts().head(25).to_dict()
    R = R[R.family.notna() & (R.family != "__present__")]
    W = R.assign(v=1).pivot_table(index="id", columns="family", values="v", aggfunc="max", fill_value=0).astype(np.uint8)
    W = W.reindex(sorted(present)).fillna(0).astype(np.uint8)
    rep["labelled_strains_without_annotation"] = int((~L["id"].isin(present)).sum())
    L = L[L["id"].isin(present)].reset_index(drop=True)
    F = W.reset_index().rename(columns={"index": "id"})
    return L, F, rep
