"""Feature set v2: canonical ACQUIRED-resistance determinants.

Why: the v1 columns are raw BV-BRC specialty-gene names. The same gene appears under several names
(sul2 / Sul2; TEM-1 / TEM family / 'Class A beta-lactamase => TEM family'), chromosomal housekeeping
targets (gyrA, rpoB, folP, acrAB ...) appear in 60-90% of genomes, and K-12 style accession ids
(AAC75xxx.1) appear in ~25% of E. coli genomes. Presence of those universal / accession-only columns
tracks the ANNOTATION BATCH (and hence time and submitting group), not resistance.

v2 maps every v1 column to ONE canonical determinant family by ordered regular expressions (first match
wins), ORs the columns of a family, and drops everything else. The same table drives the rule baseline
R0 (R0_RULES: family -> drugs), so the baseline is a literature-style 'known acquired gene present'
rule instead of a union over every database annotation.

Chromosomal / intrinsic elements (efflux pumps, regulators, target genes, species-intrinsic bla such as
K. pneumoniae SHV-1, E. coli ampC, S. aureus tet(38)/dfrC) are deliberately NOT features here; they are
reported in the audit and can be added back in the 'all' feature ablation.
"""
import re
import numpy as np

# (family, regex on the lower-cased column name). ORDER MATTERS: first match wins.
FAMILIES = [
    # ---- beta-lactamases, acquired
    ("blaCTX-M", r"ctx-?m"),
    ("blaKPC", r"\bkpc"),
    ("blaNDM", r"\bndm"),
    ("blaVIM", r"\bvim\b|vim-\d|vim family"),
    ("blaIMP", r"\bimp-\d|\bimp family|\bimp\b"),
    ("blaOXA-48like", r"oxa-?(48|181|232|162|204|244)"),
    ("blaOXA-1", r"oxa-?1\b|oxa-1 fam|oxa-?30\b"),
    ("blaOXA-other", r"\boxa-?\d+"),
    ("blaGES-VEB-PER", r"\bges-?\d|\bveb|\bper-?\d|\blap family|\bvew"),
    ("blaCMY", r"cmy|\bdha|dha/mor|\bmox|\bfox-?\d|\bact-?\d|\bmir-?\d|\bacc-?\d|cfe/lat"),
    ("blaTEM", r"\btem\b|\btem-|tem family|\bblat\b|blatem|\bbla_?t\b|blatem-1"),
    ("blaSHV-ESBL", r"shv-(2\b|2a|5|7|12|13|18|24|26|27|28|30|31|32|36|64|187)\b"),
    ("blaSHV", r"\bshv|shv family"),                   # intrinsic in K. pneumoniae; kept as its own column
    ("mecA", r"^meca$|\bmec[ac]\b|meca\b|meca1"),
    ("mecR1-mecI", r"mecr1|meci\b"),
    ("blaZ", r"^blaz|blaz family|blaz\b"),
    ("blaR1-blaI", r"blar1|blai\b|blai-"),
    # ---- aminoglycosides
    ("rmt-arm", r"\brmt[a-h]|\barma\b|\bnpma"),
    ("aac3", r"aac\(3\)|\baac3|aac\(3\)-|n\(3\)-acetyltransferase"),
    ("aac6-Ib-cr", r"aac\(6'\)-ib-cr"),
    ("aac6-Ie-aph2", r"aac\(6'\)-ie|aaca-aphd|aac\(6'\)-aph\(2"),
    ("aac6-Ib", r"aac\(6'\)-ib|aac\(6'\)-ib/aac\(6'\)-ii|aac\(6'\)-i\b"),
    ("aph3pp-strA", r"aph\(3''\)|stra\b|\baph\(3''\)-i"),
    ("aph6-strB", r"aph\(6\)|strb\b"),
    ("aph3p", r"aph\(3'\)|aph\(3\)'"),
    ("aph4", r"aph\(4\)"),
    ("aadA", r"aada|ant\(3''\)|aadb|ant\(2''\)"),
    ("ant6-ant9-ant4", r"ant\(6\)|ant\(9\)|ant\(4'\)|aad\(6\)|aadd|aadk|\bant6|\bant9"),
    # ---- sulfonamide / trimethoprim
    ("sul1", r"^sul1$|\bsul1\b"),
    ("sul2", r"^sul2$|\bsul2\b"),
    ("sul3", r"\bsul3\b"),
    ("dfrA-acquired", r"\bdfr(a\d+|b\d*|g|k|d|f|h)\b|dfra\d|dfrg|dfrk"),
    # ---- tetracyclines
    ("tetA", r"tet\(a\)|\btet_?a(_\d)?\b|tetracycline resistance, mfs efflux pump => tet\(a\)"),
    ("tetB", r"tet\(b\)|\btetb\b|tetr\(b\)|=> tet\(b\)"),
    ("tetC", r"tet\(c\)|\btetc\b"),
    ("tetD", r"tet\(d\)|\btetd\b|=> tet\(d\)"),
    ("tetM-ribosomal", r"tet\(m\)|\btetm\b|tet\(o\)|tet\(s\)|tet\(w\)|tet\(q\)|ribosomal protection"),
    ("tetK-L", r"tet\(k\)|\btetk\b|tet\(l\)|\btetl\b|=> tet\(k\)"),
    ("tet-other", r"^tet$|tet\(g\)|tet\(x\)|\btetg\b|\btetx\b|tet\(e\)|\btet\(h"),
    # ---- phenicols
    ("floR-fexA", r"flor\b|flor family|fexa|florfenicol"),
    ("cmlA", r"cmla|\bcml\b|=> cml|chloramphenicol resistance, mfs"),
    ("cat", r"\bcat[a-z0-9]*\b|cat[ab]\d? family|chloramphenicol o-acetyltransferase|\bcatb"),
    # ---- macrolide / lincosamide / streptogramin
    ("erm", r"\berm\(?[a-z]\)?|^erm|erm\("),
    ("msr", r"\bmsr\(?[a-e]\)?|msr\("),
    ("mph", r"\bmph\(?[a-g]\)?|mph\(|mph family"),
    ("mef", r"\bmef\(?[a-e]\)?|mef\("),
    ("lnu-lsa", r"\blnu|lnu\(|\blsa|\bcfr\b|\bsal\(a\)"),
    ("sat-streptothricin", r"\bsat-?\d|\bsat\d|\bstat"),
    # ---- quinolone (plasmid-mediated only; chromosomal gyrA/parC are invisible to presence features)
    ("qnr", r"\bqnr|qnr[abcds]"),
    ("oqxAB", r"\boqx"),
    ("qepA", r"\bqepa"),
    # ---- other
    ("fos", r"\bfos[a-z]?\d?\b|fosa|fosb|fosx|fosfomycin resistance"),
    ("mcr", r"\bmcr-?\d|\bmcr\b"),
    ("bleO", r"\bble[o]?\b|bleo\b"),
    ("rifampin-arr", r"\barr-?\d"),
]
_COMPILED = [(n, re.compile(rx)) for n, rx in FAMILIES]
FAMILY_NAMES = [n for n, _ in FAMILIES]

# non-acquired / ambiguous products that must not be matched by the loose patterns above
_EXCLUDE = re.compile(
    r"(?i)(efflux system|acr[abdef]|mdt[a-p]|emr[abdkr]|tolc|opmh|regulator|repressor|transcription|"
    r"dna gyrase|topoisomerase|rna polymerase|ribosomal protein|elongation factor|synthetase|"
    r"catalase|dihydrofolate reductase \(ec|dihydropteroate synthase \(ec|\bfola\b|\bfolp\b|"
    r"blaec|class c beta-lactamase \(ec 3\.5\.2\.6\) => blaec|subclass b3|tet\(38\)|tet38|\bdfrc\b|"
    r"aminoglycosides efflux|ampc)")

_ACCESSION = re.compile(r"^([a-z]{1,3}_?\d{5,}|[a-z]{2,3}\d{5,}(\.\d+)?|\d+(\.\d+)?|wp_\d+|yp_\d+|zp_\d+|nc_\d+.*|cp\d+.*)$", re.I)


def canonical_family(col):
    """Family name of a v1 column, or None if it is not an acquired determinant."""
    c = str(col).strip().lower()
    if _ACCESSION.match(c):
        return None
    # AMRFinderPlus / ResFinder style 'blaCTX-M-15', 'blaKPC-2': also try without the 'bla' prefix
    # (not for blaZ / blaR1 / blaI, whose names contain it)
    if c.startswith("bla") and len(c) > 4 and not re.match(r"bla(z|r1|i)\b", c):
        fam = canonical_family(c[3:].lstrip("_- "))
        if fam:
            return fam
    for name, rx in _COMPILED:
        if rx.search(c):
            # exclusion only for the loose, product-text matches; short gene symbols are trusted
            if len(c) > 25 and _EXCLUDE.search(c) and name not in ("blaCTX-M", "blaKPC", "blaNDM"):
                return None
            if name == "blaSHV" and c.startswith("class a"):
                return "blaSHV"
            return name
    return None


def family_map(columns):
    """{family: [v1 columns]} over the columns given."""
    out = {}
    for col in columns:
        fam = canonical_family(col)
        if fam:
            out.setdefault(fam, []).append(col)
    return out


def build_v2(F):
    """F: DataFrame (genomes x v1 columns, 0/1). Returns (DataFrame genomes x families, audit dict)."""
    import pandas as pd
    fm = family_map(F.columns)
    V = {fam: (F[cols].values.max(axis=1) > 0).astype(np.uint8) for fam, cols in fm.items()}
    V2 = pd.DataFrame(V, index=F.index)
    dropped = [c for c in F.columns if canonical_family(c) is None]
    prev = F.mean()
    audit = {
        "v1_columns": int(F.shape[1]), "v2_families": int(V2.shape[1]),
        "v1_columns_mapped": int(sum(len(v) for v in fm.values())),
        "v1_columns_dropped": len(dropped),
        "dropped_with_prevalence_ge_0.5": int((prev[dropped] >= 0.5).sum()),
        "dropped_accession_like": int(sum(bool(_ACCESSION.match(str(c))) for c in dropped)),
    }
    return V2, audit


# ------------------------------------------------------------------ rule baseline (R0 v2)
# family -> drugs it is a recognised acquired determinant for. Names match config drug names (lower case).
# Source of the rules: standard textbook / ResFinder-style associations. They are fixed BEFORE looking at labels.
_BL_ESBL = ["ceftazidime", "ceftriaxone"]
R0_RULES = {
    "blaCTX-M": _BL_ESBL + ["ampicillin", "amoxicillin/clavulanic acid"],
    "blaCMY": _BL_ESBL + ["ampicillin", "amoxicillin/clavulanic acid", "cefoxitin"],
    "blaSHV-ESBL": _BL_ESBL + ["ampicillin"],
    "blaGES-VEB-PER": _BL_ESBL + ["ampicillin"],
    "blaKPC": _BL_ESBL + ["meropenem", "ampicillin", "amoxicillin/clavulanic acid"],
    "blaNDM": _BL_ESBL + ["meropenem", "ampicillin", "amoxicillin/clavulanic acid"],
    "blaVIM": _BL_ESBL + ["meropenem", "ampicillin"],
    "blaIMP": _BL_ESBL + ["meropenem", "ampicillin"],
    "blaOXA-48like": ["meropenem", "ampicillin", "amoxicillin/clavulanic acid"],
    "blaOXA-1": ["ampicillin", "amoxicillin/clavulanic acid"],
    "blaTEM": ["ampicillin"],
    "mecA": ["cefoxitin"],
    "blaZ": [],                                   # penicillin only; none of the 24 drugs
    "aac3": ["gentamicin"],
    "aac6-Ie-aph2": ["gentamicin"],
    "rmt-arm": ["gentamicin"],
    "aph3pp-strA": ["streptomycin"],
    "aph6-strB": ["streptomycin"],
    "aadA": ["streptomycin"],
    "sul1": ["trimethoprim/sulfamethoxazole"],
    "sul2": ["trimethoprim/sulfamethoxazole"],
    "sul3": ["trimethoprim/sulfamethoxazole"],
    "dfrA-acquired": ["trimethoprim/sulfamethoxazole"],
    "tetA": ["tetracycline"], "tetB": ["tetracycline"], "tetC": ["tetracycline"], "tetD": ["tetracycline"],
    "tetM-ribosomal": ["tetracycline"], "tetK-L": ["tetracycline"], "tet-other": ["tetracycline"],
    "floR-fexA": ["chloramphenicol"], "cmlA": ["chloramphenicol"], "cat": ["chloramphenicol"],
    "erm": ["erythromycin", "clindamycin"], "msr": ["erythromycin"], "mph": ["erythromycin"],
    "mef": ["erythromycin"], "lnu-lsa": ["clindamycin"],
    "qnr": ["ciprofloxacin"], "qepA": ["ciprofloxacin"], "aac6-Ib-cr": ["ciprofloxacin"], "oqxAB": [],
}


def r0_families(drug):
    """Families that a rule says confer resistance to `drug`."""
    return sorted(f for f, ds in R0_RULES.items() if drug in ds)


# ------------------------------------------------------------------ pipeline glue (notebook 13)
def build_features_v2(species=None):
    """Derive features_v2__<species> from the frozen features_genes_v1 tables (no internet needed). Returns an audit dict."""
    import pandas as pd
    import pipeline as PL
    from rp_utils import write_json
    P = PL.paths()
    f1 = PL.load_shards("features_genes_v1").drop_duplicates("genome_id")
    out = {}
    for sp, sub in f1.groupby("species"):
        if species and sp not in species:
            continue
        F = sub.drop(columns=["species"]).set_index("genome_id").fillna(0).astype(np.uint8)
        F = F.loc[:, F.sum(axis=0) > 0]
        V2, a = build_v2(F)
        V2 = V2.loc[:, V2.sum(axis=0) > 0]
        V2.insert(0, "species", sp)
        PL.save_table(V2.reset_index(), f"features_v2__{PL.slug(sp)}")
        a["families_kept"] = list(V2.columns[1:])
        a["genomes"] = int(len(V2))
        a["genomes_with_no_family"] = int((V2.drop(columns="species").sum(axis=1) == 0).sum())
        out[sp] = a
    write_json(f"{P['audit']}/feature_v2_audit.json", out)
    return out


def batch_probe(species=None, seed=7):
    """Evidence for the annotation-batch shortcut: how well do the columns v2 DISCARDS predict the isolation year
    (late vs early, split at the median year), compared with the v2 features themselves? AUROC by 5-fold CV, grouped by year-free random folds.
    High AUROC on discarded (universal / accession / product-name) columns = those columns encode annotation era, not resistance."""
    import pandas as pd
    import pipeline as PL
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    lab = PL.load_shards("labels_v1").drop_duplicates("genome_id").set_index("genome_id")
    f1 = PL.load_shards("features_genes_v1").drop_duplicates("genome_id")
    rows = []
    for sp, sub in f1.groupby("species"):
        if species and sp not in species:
            continue
        F = sub.drop(columns=["species"]).set_index("genome_id").fillna(0).astype(np.uint8)
        F = F.loc[:, F.sum(axis=0) > 0]
        yr = lab["year"].reindex(F.index)
        ok = yr.notna()
        F, yr = F[ok.values], yr[ok.values]
        late = (yr > yr.median()).astype(int).values
        keep = [canonical_family(c) is not None for c in F.columns]
        kept, dropped = F.loc[:, keep], F.loc[:, [not k for k in keep]]
        acc = [c for c in dropped.columns if _ACCESSION.match(str(c).lower())]
        for name, X in [("v2 families (kept)", build_v2(F)[0]), ("discarded columns (all)", dropped), ("discarded: accession-like only", dropped[acc] if acc else dropped.iloc[:, :0])]:
            if X.shape[1] == 0:
                continue
            sc = []
            for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, late):
                m = LogisticRegression(C=0.5, max_iter=300).fit(X.values[tr], late[tr])
                sc.append(roc_auc_score(late[te], m.predict_proba(X.values[te])[:, 1]))
            rows.append({"species": sp, "feature_group": name, "n_columns": int(X.shape[1]), "auroc_year_late_vs_early": float(np.mean(sc))})
    return pd.DataFrame(rows)
