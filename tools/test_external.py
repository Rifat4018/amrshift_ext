import io, os, sys, zipfile, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np, pandas as pd
import external as X

assert X.norm_drug("Trimethoprim-Sulfamethoxazole") == "trimethoprim/sulfamethoxazole"
assert X.norm_drug("amoxicillin-clavulanate") == "amoxicillin/clavulanic acid" and X.norm_drug("CAZ") == "ceftazidime"
assert X.norm_species("Escherichia coli O157") == "Escherichia coli" and X.norm_species("Salmonella enterica subsp. enterica") == "Salmonella enterica"
assert X.norm_sir("Resistant") == 1 and X.norm_sir("S") == 0 and X.norm_sir("Intermediate") is None

# EBI-like fake tables
ph = pd.DataFrame({"BioSample_ID": ["SAMN1", "SAMN1", "SAMN2", "SAMN3", "SAMN3", "SAMN4"],
                   "species": ["Escherichia coli"] * 4 + ["Klebsiella pneumoniae", "Bacillus"],
                   "antibiotic_name": ["ampicillin", "ceftazidime", "ampicillin", "ampicillin", "ampicillin", "ampicillin"],
                   "phenotype": ["resistant", "susceptible", "susceptible", "resistant", "susceptible", "resistant"],
                   "collection_year": [2015, 2015, 2016, 2017, 2017, 2018], "country": ["UK"] * 6, "database": ["bvbrc", "bvbrc", "x", "x", "x", "x"]})
gt = pd.DataFrame({"BioSample_ID": ["SAMN1", "SAMN1", "SAMN2", "SAMN3", "SAMN3"],
                   "gene_symbol": ["blaCTX-M-15", "gyrA_S83L", "blaTEM-1", "tet(A)", "blaKPC-2"],
                   "element_type": ["AMR", "AMR", "AMR", "AMR", "AMR"], "method": ["BLAST", "POINT", "BLAST", "BLAST", "BLAST"]})
L, F, rep = X.harmonise_ebi(ph, gt)
assert set(L.species) == {"Escherichia coli"}, L
assert len(L) == 4 and list(F.columns).count("id") == 1 and L.year.min() == 2015, (L, F)
assert rep["point_mutation_rows_dropped"] == 1 and rep["rows_four_species"] == 5
f1 = F.set_index("id")
assert f1.loc["SAMN1", "blaCTX-M"] == 1 and f1.loc["SAMN2", "blaTEM"] == 1 and "gyrA" not in f1.columns
sm = pd.DataFrame({"genome_id": ["1", "2"], "biosample_accession": ["SAMN2", None]})
Lf = X.overlap_flag(L, sm)
assert Lf.in_bvbrc.sum() == 1 and X.cell_counts(Lf).n_new.sum() == 3
cov = X.family_coverage(F, pd.DataFrame(columns=["blaTEM", "blaVIM"]))
assert cov["train_not_in_external"] == ["blaVIM"]

# missing columns -> graceful report
Lx, Fx, rx = X.harmonise_ebi(ph.rename(columns={"phenotype": "zzz"}), gt)
assert Lx.empty and any("MISSING" in n for n in rx["notes"])

# Liverpool-like fake
d = tempfile.mkdtemp()
tidy = pd.DataFrame({"genome_id": ["s1", "s2", "s3"], "genome_name": ["E. coli"] * 3, "disk_AMP": ["R", "S", "I"], "disk_CAZ": ["S", "R", "R"], "mic_AMP": ["8", "2", "4"]})
tp = os.path.join(d, "meta_data_tidy.txt"); tidy.to_csv(tp, sep="\t", index=False)
zp = os.path.join(d, "annots.zip")
with zipfile.ZipFile(zp, "w") as z:
    z.writestr("annots/s1.tsv", "Gene symbol\tElement type\tMethod\nblaCTX-M-15\tAMR\tALLELE\ngyrA_S83L\tAMR\tPOINT\n")
    z.writestr("annots/s2.tsv", "Gene symbol\tElement type\tMethod\nblaTEM-1\tAMR\tEXACT\nfimH\tVIRULENCE\tBLAST\n")
    z.writestr("annots/s3.tsv", "Gene symbol\tElement type\tMethod\n")
Ll, Fl, rl = X.load_liverpool(tp, zp)
assert len(Ll) == 5 and set(Ll.drug) == {"ampicillin", "ceftazidime"} and rl["strains_with_annotation_file"] == 3, (Ll, rl)
fl = Fl.set_index("id")
assert fl.loc["s1", "blaCTX-M"] == 1 and fl.loc["s2", "blaTEM"] == 1 and fl.loc["s3"].sum() == 0
sr = X.schema_report(ph, "t"); assert sr["columns"]["species"]["nunique"] == 3
print("EXTERNAL TESTS PASSED")
