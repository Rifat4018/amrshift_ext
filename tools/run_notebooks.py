"""
Run generated notebooks end-to-end OFFLINE (no Jupyter): each notebook's code cells are concatenated
and executed in a fresh Python process, in order, sharing one RP_WORK folder (= Kaggle's /kaggle/working
carried over via attached outputs). SMOKE=False is rewritten to SMOKE=True. Cell failures report the cell.
Usage: python tools/run_notebooks.py nb1.ipynb nb2.ipynb ...   (names inside ./notebooks)
"""
import json, os, subprocess, sys, tempfile, time

HERE = os.path.dirname(os.path.abspath(__file__)); PKG = os.path.dirname(HERE)
names = sys.argv[1:]
tmp = tempfile.mkdtemp(prefix="nbrun_")
env = dict(os.environ, RP_WORK=os.path.join(tmp, "work"), RP_INPUT=os.path.join(tmp, "input"), PYTHONUNBUFFERED="1", MPLBACKEND="Agg")
os.makedirs(env["RP_WORK"]); os.makedirs(env["RP_INPUT"])
ok = True
for n in names:
    nb = json.load(open(os.path.join(PKG, "notebooks", n)))
    lines = []
    for i, c in enumerate(nb["cells"]):
        if c["cell_type"] != "code":
            continue
        src = "".join(c["source"]).replace("SMOKE = False", "SMOKE = True", 1)
        src = "\n".join(l for l in src.splitlines() if not l.lstrip().startswith(("%", "!")))
        lines.append(f"__cell__ = {i}\n" + src + "\n")
    script = os.path.join(tmp, n.replace(".ipynb", ".py"))
    body = "import traceback\n_cells = " + repr(lines) + "\n_ns = {'__name__': '__main__'}\nfor _k, _c in enumerate(_cells):\n    try:\n        exec(compile(_c, 'cell%d' % _k, 'exec'), _ns)\n    except Exception:\n        traceback.print_exc(); print('FAILED in code cell', _k); raise SystemExit(1)\n"
    open(script, "w").write(body)
    t0 = time.time()
    r = subprocess.run([sys.executable, script], cwd=PKG, env=env, capture_output=True, text=True)
    print(f"{'PASS' if r.returncode == 0 else 'FAIL'}  {n}  ({time.time() - t0:.0f}s)")
    if r.returncode != 0:
        print(r.stdout[-2500:]); print(r.stderr[-3500:]); ok = False; break
print("ALL NOTEBOOKS PASSED" if ok else "STOPPED ON FAILURE"); print("work dir:", env["RP_WORK"])
sys.exit(0 if ok else 1)
