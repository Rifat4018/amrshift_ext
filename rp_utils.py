"""
Shared utilities for the Kaggle-only research program (Track A and Track B).

Everything here is CPU-only and standard-library + numpy/pandas, so it can be
imported by every notebook before any GPU library.

Paths can be overridden with environment variables (used by tools/smoke_test.py);
on Kaggle the defaults are correct:
    RP_INPUT  (default /kaggle/input)
    RP_WORK   (default /kaggle/working)
"""
import csv
import hashlib
import importlib
import importlib.metadata as importlib_metadata
import json
import os
import platform
import random
import shutil
import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from datetime import datetime, timezone

INPUT_ROOT = os.environ.get("RP_INPUT", "/kaggle/input")
WORK_DIR = os.environ.get("RP_WORK", "/kaggle/working")

STATUSES = ("proposed", "executed", "failed", "reproduced", "verified")


def utcnow():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# --------------------------------------------------------------------------
# seeds, hashing, json
# --------------------------------------------------------------------------
def set_seed(seed=42):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except Exception:
        pass
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def sha256_obj(obj):
    """Stable hash of any JSON-serialisable object."""
    return sha256_bytes(json.dumps(obj, sort_keys=True, default=str).encode("utf-8"))


def write_json(path, obj, indent=2):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=indent, default=str)
    os.replace(tmp, path)
    return path


def read_json(path, default=None):
    if not os.path.exists(path):
        return default
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# --------------------------------------------------------------------------
# input discovery
# --------------------------------------------------------------------------
def show_inputs(depth=4, max_files_per_dir=8):
    """Print everything mounted under /kaggle/input so you can confirm what is
    attached to THIS notebook before running further cells."""
    root0 = INPUT_ROOT
    if not os.path.isdir(root0):
        print(f"[show_inputs] {root0} does not exist (no inputs attached).")
        return
    for root, dirs, files in os.walk(root0):
        dirs[:] = sorted(d for d in dirs if d != ".ipynb_checkpoints")
        level = root.replace(root0, "").count(os.sep)
        if level > depth:
            dirs[:] = []
            continue
        indent = "  " * level
        print(f"{indent}{root}/")
        for fn in sorted(files)[:max_files_per_dir]:
            print(f"{indent}  {fn}")
        if len(files) > max_files_per_dir:
            print(f"{indent}  ... +{len(files) - max_files_per_dir} more files")


def find_code_root(marker_files, search_roots=None):
    """Find the folder (under /kaggle/input) that contains all `marker_files`."""
    marker = set(marker_files)
    for base in (search_roots or [INPUT_ROOT, os.getcwd()]):
        if not os.path.isdir(base):
            continue
        for root, dirs, files in os.walk(base):
            if marker <= set(files):
                return root
            # do not descend into huge data trees
            if root.count(os.sep) - base.count(os.sep) > 6:
                dirs[:] = []
    return None


def find_files(patterns, roots=None, max_depth=8):
    """Return a sorted list of files under `roots` whose name matches any glob."""
    import fnmatch
    out = []
    for base in (roots or [INPUT_ROOT, WORK_DIR]):
        if not os.path.isdir(base):
            continue
        for root, dirs, files in os.walk(base):
            if root.count(os.sep) - base.count(os.sep) > max_depth:
                dirs[:] = []
                continue
            for fn in files:
                if any(fnmatch.fnmatch(fn, p) for p in patterns):
                    out.append(os.path.join(root, fn))
    return sorted(out)


def ensure_dirs(root, names):
    paths = {}
    for n in names:
        p = os.path.join(root, n)
        os.makedirs(p, exist_ok=True)
        paths[n] = p
    return paths


# --------------------------------------------------------------------------
# environment audit
# --------------------------------------------------------------------------
def _can_connect(host, port=443, timeout=4):
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except Exception:
        return False


def _ram_gb():
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemTotal"):
                    return round(int(line.split()[1]) / 1024 / 1024, 2)
    except Exception:
        pass
    return None


def env_audit(packages=(), check_internet=True):
    """Collect python / torch / cuda / gpu / ram / disk / internet / package versions."""
    info = {
        "utc": utcnow(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "ram_gb": _ram_gb(),
        "on_kaggle": bool(os.environ.get("KAGGLE_KERNEL_RUN_TYPE") or os.path.exists("/kaggle")),
        "kaggle_run_type": os.environ.get("KAGGLE_KERNEL_RUN_TYPE"),
        "input_root": INPUT_ROOT,
        "work_dir": WORK_DIR,
    }
    try:
        du = shutil.disk_usage(WORK_DIR if os.path.isdir(WORK_DIR) else ".")
        info["disk_free_gb"] = round(du.free / 1e9, 1)
        info["disk_total_gb"] = round(du.total / 1e9, 1)
    except Exception:
        pass
    # torch / cuda
    info["torch"] = None
    info["cuda_available"] = False
    info["gpus"] = []
    try:
        import torch
        info["torch"] = torch.__version__
        info["cuda_available"] = bool(torch.cuda.is_available())
        info["cuda_version"] = getattr(torch.version, "cuda", None)
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                p = torch.cuda.get_device_properties(i)
                info["gpus"].append({"index": i, "name": p.name,
                                     "memory_gb": round(p.total_memory / 1e9, 1)})
    except Exception as e:
        info["torch_error"] = repr(e)[:200]
    if not info["gpus"]:
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                                 capture_output=True, text=True, timeout=10)
            if out.returncode == 0 and out.stdout.strip():
                info["nvidia_smi"] = out.stdout.strip().splitlines()
        except Exception:
            pass
    pk = {}
    for name in packages:
        try:
            pk[name] = importlib_metadata.version(name)
        except Exception:
            pk[name] = None
    info["packages"] = pk
    if check_internet:
        info["internet"] = {h: _can_connect(h) for h in
                            ("pypi.org", "huggingface.co", "github.com", "export.arxiv.org")}
    info["accelerator"] = (info["gpus"][0]["name"] if info["gpus"] else "none")
    return info


def gpu_guard(expect_gpu):
    """Print a loud warning if a CPU notebook runs with a GPU on (wastes quota),
    or a GPU notebook runs without one."""
    try:
        import torch
        has = bool(torch.cuda.is_available())
    except Exception:
        has = False
    if expect_gpu and not has:
        print("!! WARNING: this notebook expects a GPU but none is visible. "
              "Settings -> Accelerator -> GPU T4 x2 (or P100), then restart.")
    if (not expect_gpu) and has:
        print("!! WARNING: this notebook is CPU-only but a GPU is on. "
              "Turn the accelerator off (Settings -> Accelerator -> None) to save GPU quota.")
    return has


@contextmanager
def timer(name="step"):
    t0 = time.time()
    yield
    print(f"[timer] {name}: {time.time() - t0:.1f}s")


# --------------------------------------------------------------------------
# experiment registry + compute ledger (csv, append/update, crash-safe)
# --------------------------------------------------------------------------
REG_FIELDS = ["exp_id", "track", "kind", "status", "seed", "config_json", "started_utc",
              "finished_utc", "runtime_s", "output_path", "notes"]
LEDGER_FIELDS = ["exp_id", "accelerator", "gpu_name", "start_utc", "elapsed_s",
                 "est_remaining", "output_location", "notes"]


def _read_csv_rows(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _write_csv_rows(path, fields, rows):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    os.replace(tmp, path)


class Registry:
    """experiment_registry.csv: one row per experiment id. Status is one of STATUSES."""

    def __init__(self, path, track):
        self.path = path
        self.track = track

    def rows(self):
        return _read_csv_rows(self.path)

    def get(self, exp_id):
        for r in self.rows():
            if r["exp_id"] == exp_id:
                return r
        return None

    def upsert(self, exp_id, kind="", status="proposed", seed="", config=None,
               output_path="", notes="", runtime_s="", started=None, finished=None):
        assert status in STATUSES, f"status must be one of {STATUSES}"
        rows = self.rows()
        row = None
        for r in rows:
            if r["exp_id"] == exp_id:
                row = r
                break
        if row is None:
            row = {k: "" for k in REG_FIELDS}
            row["exp_id"] = exp_id
            rows.append(row)
        row["track"] = self.track
        if kind:
            row["kind"] = kind
        row["status"] = status
        if seed != "":
            row["seed"] = seed
        if config is not None:
            row["config_json"] = json.dumps(config, sort_keys=True, default=str)
        if started:
            row["started_utc"] = started
        if finished:
            row["finished_utc"] = finished
        if runtime_s != "":
            row["runtime_s"] = runtime_s
        if output_path:
            row["output_path"] = output_path
        if notes:
            row["notes"] = notes
        _write_csv_rows(self.path, REG_FIELDS, rows)
        return row

    @contextmanager
    def run(self, exp_id, kind="", seed="", config=None, output_path=""):
        """with reg.run('A04_x', ...): ...   -> status executed / failed + runtime."""
        t0 = time.time()
        self.upsert(exp_id, kind=kind, status="proposed", seed=seed, config=config,
                    output_path=output_path, started=utcnow())
        try:
            yield
        except BaseException as e:
            self.upsert(exp_id, status="failed", runtime_s=round(time.time() - t0, 1),
                        finished=utcnow(), notes=f"{type(e).__name__}: {str(e)[:200]}")
            raise
        else:
            self.upsert(exp_id, status="executed", runtime_s=round(time.time() - t0, 1),
                        finished=utcnow())


class Ledger:
    """compute_ledger.csv: one row per GPU/CPU job."""

    def __init__(self, path):
        self.path = path

    def add(self, exp_id, elapsed_s, accelerator="none", gpu_name="", est_remaining="",
            output_location="", notes="", start_utc=None):
        rows = _read_csv_rows(self.path)
        rows.append({"exp_id": exp_id, "accelerator": accelerator, "gpu_name": gpu_name,
                     "start_utc": start_utc or utcnow(), "elapsed_s": round(float(elapsed_s), 1),
                     "est_remaining": est_remaining, "output_location": output_location,
                     "notes": notes})
        _write_csv_rows(self.path, LEDGER_FIELDS, rows)

    def total_hours(self, accelerator_contains=""):
        rows = _read_csv_rows(self.path)
        s = 0.0
        for r in rows:
            if accelerator_contains and accelerator_contains.lower() not in (r.get("accelerator", "") + r.get("gpu_name", "")).lower():
                continue
            try:
                s += float(r["elapsed_s"])
            except Exception:
                pass
        return round(s / 3600, 2)

    @contextmanager
    def track(self, exp_id, accelerator="none", gpu_name="", output_location="", notes=""):
        t0 = time.time()
        start = utcnow()
        try:
            yield
        finally:
            self.add(exp_id, time.time() - t0, accelerator, gpu_name, "", output_location, notes, start)


# --------------------------------------------------------------------------
# persistence across Kaggle sessions
# --------------------------------------------------------------------------
def restore_previous(work_track_root, marker="experiment_registry.csv", skip_dirs=("__pycache__",),
                     max_depth=10):
    """Copy files from a previous notebook's output (attached under /kaggle/input) into this
    session's working tree, never overwriting existing files. Merges the registry and ledger.
    Returns the list of source roots that were restored."""
    restored = []
    if not os.path.isdir(INPUT_ROOT):
        return restored
    for root, dirs, files in os.walk(INPUT_ROOT):
        depth = root.replace(INPUT_ROOT, "").count(os.sep)
        if depth > max_depth:
            dirs[:] = []
            continue
        if marker in files and os.path.basename(root) == os.path.basename(work_track_root):
            restored.append(root)
            dirs[:] = []
            for r2, d2, f2 in os.walk(root):
                rel = os.path.relpath(r2, root)
                for fn in f2:
                    src = os.path.join(r2, fn)
                    dst = os.path.join(work_track_root, rel, fn)
                    if fn in ("experiment_registry.csv", "compute_ledger.csv"):
                        _merge_csv(src, dst)
                        continue
                    if fn in ("frozen_configs.json", "test_access_log.json") and os.path.exists(dst):
                        _merge_json(src, dst)          # several accounts each froze/used their own model tag
                        continue
                    if not os.path.exists(dst):
                        os.makedirs(os.path.dirname(dst), exist_ok=True)
                        shutil.copy2(src, dst)
    return restored


def _merge_csv(src, dst):
    a = _read_csv_rows(src)
    if not a:
        return
    b = _read_csv_rows(dst)
    if not b:
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(src, dst)
        return
    fields = list(b[0].keys())
    if os.path.basename(dst) == "experiment_registry.csv":
        # registry: one row per exp_id; this session's row wins, otherwise keep the restored one
        have = {r["exp_id"] for r in b}
        merged = b + [r for r in a if r["exp_id"] not in have]
    else:
        # ledger: rows legitimately share exp_id; de-duplicate on full content
        seen, merged = set(), []
        for r in b + a:
            k = json.dumps(r, sort_keys=True)
            if k not in seen:
                seen.add(k)
                merged.append(r)
    _write_csv_rows(dst, fields, merged)


def _merge_json(src, dst):
    """dict files: union of keys (existing wins); list files: concatenation without duplicates."""
    try:
        a, b = json.load(open(dst)), json.load(open(src))
    except Exception:
        return
    if isinstance(a, dict) and isinstance(b, dict):
        for k, v in b.items():
            a.setdefault(k, v)
    elif isinstance(a, list) and isinstance(b, list):
        a += [x for x in b if x not in a]
    else:
        return
    with open(dst, "w") as f:
        json.dump(a, f, indent=2)


def verify_outputs(paths):
    """Read every output back and print a table. Raises if anything is missing/empty."""
    bad = []
    for p in paths:
        ok, note = os.path.exists(p) and os.path.getsize(p) > 0, ""
        if ok:
            try:
                if p.endswith(".json"):
                    with open(p) as f:
                        json.load(f)
                elif p.endswith(".csv"):
                    with open(p, newline="") as f:
                        next(csv.reader(f))
            except Exception as e:
                ok, note = False, f"unreadable: {e}"
        else:
            note = "missing/empty"
        print(f"  [{'OK ' if ok else 'BAD'}] {p} ({os.path.getsize(p) if os.path.exists(p) else 0} bytes) {note}")
        if not ok:
            bad.append(p)
    if bad:
        raise RuntimeError(f"{len(bad)} output(s) failed verification: {bad}")
    return True


def append_progress(path, title, lines):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(f"\n## {title}  ({utcnow()})\n")
        for ln in lines:
            f.write(f"- {ln}\n")


def init_track_files(track_root, track_name):
    """Create README.md, progress_report.md, experiment_registry.csv, compute_ledger.csv if missing."""
    os.makedirs(track_root, exist_ok=True)
    reg = os.path.join(track_root, "experiment_registry.csv")
    led = os.path.join(track_root, "compute_ledger.csv")
    if not os.path.exists(reg):
        _write_csv_rows(reg, REG_FIELDS, [])
    if not os.path.exists(led):
        _write_csv_rows(led, LEDGER_FIELDS, [])
    rd = os.path.join(track_root, "README.md")
    if not os.path.exists(rd):
        with open(rd, "w") as f:
            f.write(f"# {track_name}\n\nGenerated inside Kaggle. See `progress_report.md`, "
                    f"`experiment_registry.csv`, `compute_ledger.csv`, `environment_manifest.json`.\n")
    pr = os.path.join(track_root, "progress_report.md")
    if not os.path.exists(pr):
        with open(pr, "w") as f:
            f.write(f"# Progress report - {track_name}\n")
    return Registry(reg, track_name), Ledger(led)


def free_disk_gb(path=None):
    try:
        return round(shutil.disk_usage(path or WORK_DIR).free / 1e9, 1)
    except Exception:
        return None
