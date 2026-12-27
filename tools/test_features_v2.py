import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import features_v2 as FV
import numpy as np, pandas as pd
cases = {"blaKPC-2": "blaKPC", "blaCTX-M-15": "blaCTX-M", "blaTEM-1": "blaTEM", "TEM family": "blaTEM", "Tet(A)": "tetA", "tetA": "tetA", "sul2": "sul2", "Sul2": None if False else "sul2",
         "dfrA17": "dfrA-acquired", "mecA": "mecA", "blaZ": "blaZ", "qnrS1": "qnr", "ermB": "erm", "Erm(C)": "erm", "AAC(6')-Ib-cr": "aac6-Ib-cr",
         "gyrA": None, "AAC75136.1": None, "WP_001443153.1": None, "blaEC family": None, "tet(38)": None, "dfrC": None, "vgaC": None, "acrB": None,
         "Multidrug efflux system AcrAB-TolC": None, "Catalase-peroxidase KatG (EC 1.11.1.21)": None, "Dihydrofolate reductase (EC 1.5.1.3)": None}
bad = {k: (FV.canonical_family(k), v) for k, v in cases.items() if FV.canonical_family(k) != v}
assert not bad, bad
F = pd.DataFrame({"TEM-1": [1, 0], "TEM family": [0, 1], "gyrA": [1, 1], "tetA": [0, 1]}, index=["g1", "g2"])
V, a = FV.build_v2(F)
assert list(V.columns) == ["blaTEM", "tetA"] and V.loc["g1", "blaTEM"] == 1 and V.loc["g2", "blaTEM"] == 1 and a["v1_columns_dropped"] == 1
assert "blaTEM" in FV.r0_families("ampicillin") and "mecA" in FV.r0_families("cefoxitin") and FV.r0_families("ciprofloxacin") == ["aac6-Ib-cr", "qepA", "qnr"]
print("FEATURES_V2 TESTS PASSED")
