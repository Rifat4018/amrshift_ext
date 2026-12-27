"""Tiny nbformat-4 writer (no Jupyter needed) + the standard notebook header and bootstrap used by every notebook."""
import json
import os
import textwrap


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": textwrap.dedent(s).strip("\n").splitlines(True)}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": textwrap.dedent(s).strip("\n").splitlines(True)}


def header(nid, title, purpose, attach, datasets, settings, runtime, outputs, verify, recovery, nxt):
    def bl(items):
        return "\n".join(f"- {x}" for x in items)
    text = "\n\n".join([
        f"# {nid} - {title}",
        f"**Purpose.** {purpose}",
        "**Prerequisites - click *Add Data* and attach:**\n" + bl(attach),
        f"**Kaggle datasets used (your names):** {datasets}",
        f"**Notebook settings.** {settings}",
        f"**Expected runtime.** {runtime}",
        "**Expected output files** (under `/kaggle/working/research_program/amrshift/`):\n" + bl(outputs),
        f"**How to verify.** {verify}",
        f"**If it fails or the session dies.** {recovery}",
        f"**Next step.** {nxt}"])
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(True)}


def write_notebook(path, cells, internet=False):
    nb = {"cells": cells, "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
        "kaggle": {"accelerator": "none", "isInternetEnabled": internet, "language": "python",
                   "sourceType": "notebook", "isGpuEnabled": False}},
        "nbformat": 4, "nbformat_minor": 5}
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(nb, f, indent=1)
    return path


BOOT = '''
import os, sys, json
SMOKE = False          # True => CPU dry run on SYNTHETIC data: tests the pipeline, the numbers are NOT results
os.environ["RP_SMOKE"] = "1" if SMOKE else "0"
def _find_code_root(markers=("bvbrc.py", "rp_utils.py", "config.py")):
    for base in ("/kaggle/input", os.getcwd()):
        for root, dirs, files in os.walk(base):
            if root.replace(base, "").count(os.sep) > 8:
                dirs[:] = []; continue
            if set(markers) <= set(files):
                return root
    raise FileNotFoundError("code package not found: Add Data -> your amrshift_ext code dataset (plan/00-START-HERE.md)")
CODE = _find_code_root(); sys.path.insert(0, CODE); sys.path.insert(0, os.path.join(CODE, "tools"))
import config as cfg
if cfg.SMOKE:
    cfg.apply_smoke()
from rp_utils import show_inputs, ensure_dirs, restore_previous, write_json, read_json, set_seed, utcnow, init_track_files, verify_outputs
import pipeline as PL
set_seed(cfg.SEED); ensure_dirs(cfg.ROOT, cfg.SUBDIRS)
REG, LED = init_track_files(cfg.ROOT, "AMR prediction under lineage, time and geography shift")
P = PL.paths()
print("code version:", getattr(cfg, "CODE_VERSION", "OLD (< v1i)"), "| code root:", CODE, "| outputs:", cfg.ROOT, "| SMOKE =", cfg.SMOKE)
'''

RESTORE = '''
# restore the outputs of earlier notebooks that you attached (never overwrites; merges registry / ledger / frozen hashes)
print("restored from:", restore_previous(cfg.ROOT))
'''
