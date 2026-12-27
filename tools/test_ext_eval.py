import os, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
import ext_eval as XE, assets as A
rng = np.random.RandomState(0)
n = 300; y = rng.randint(0, 2, n); ids = [f"i{k}" for k in range(n)]
S = pd.DataFrame({"M": np.clip(y * 0.6 + rng.rand(n) * 0.4, 0, 1)}, index=pd.Index(ids, name="id"))
L = pd.DataFrame({"id": ids, "species": "E", "drug": "d", "y": y, "year": 2020, "in_bvbrc": False})
r = XE.evaluate({("E", "d"): S}, L, n_boot=20)
assert r.evaluated.all() and r.balanced_accuracy.iloc[0] > 0.9
r2 = XE.evaluate({("E", "d"): S}, L.head(50), n_boot=5)
assert not r2.evaluated.any() and "floor" in r2.reason.iloc[0]
try:
    XE.evaluate({("E", "d"): S}, L.drop(columns="in_bvbrc"), n_boot=5); raise SystemExit("guard missing")
except RuntimeError:
    pass
L3 = L.copy(); L3.loc[:99, "in_bvbrc"] = True
assert XE.evaluate({("E", "d"): S}, L3, n_boot=5).n.iloc[0] == 200
d = tempfile.mkdtemp(); p = A.latex_table(pd.DataFrame({"a": [0.1, 0.9]}, index=["x", "y"]), d + "/t.tex", "c", "l", best={"a": "max"})
t = open(p).read(); assert "\\textbf{0.900}" in t and "\\textbf{0.100}" not in t
print("EXT_EVAL TESTS PASSED")
