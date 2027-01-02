#!/usr/bin/env python3
"""Generates two optimized Kaggle GPU T4 x2 notebooks for remaining Stage 5 official-sampling seeds:
  1. notebooks/C_BARR_Kaggle_S5_Fast_T4x2.ipynb     (SmolLM3-3B seeds 43-44 + Qwen3.5-4B seed 44, 2x T4 sharded)
  2. notebooks/C_BARR_Kaggle_S5_Nemotron_T4x2.ipynb (Nemotron-Nano-9B-v2 seeds 42-44, 2x T4 device_map=auto)
"""

from __future__ import annotations

import ast
import json
import pathlib

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


def _md(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [ln + "\n" for ln in text.strip("\n").splitlines()],
    }


def _code(code: str) -> dict:
    src = code.strip("\n")
    ast.parse(src)
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [ln + "\n" for ln in src.splitlines()],
    }


COMMON_SETUP_CELL = """
# === Cell 1: Hardware Probe, Temp Workspace, and Dependency Setup ===
import os
import pathlib
import shutil
import subprocess
import sys
import torch

REPO_URL = "https://github.com/dolong2110/C-BARR.git"
TEMP_ROOT = pathlib.Path("/kaggle/temp" if pathlib.Path("/kaggle/temp").exists() else "/tmp/cbarr_kaggle")
TEMP_ROOT.mkdir(parents=True, exist_ok=True)
REPO_DIR = TEMP_ROOT / "C-BARR"
HF_CACHE_DIR = TEMP_ROOT / "hf_cache"
HF_CACHE_DIR.mkdir(parents=True, exist_ok=True)

OUT_EXPORT_DIR = pathlib.Path("/kaggle/working/cbarr_outputs" if pathlib.Path("/kaggle/working").exists() else "/tmp/cbarr_outputs")
OUT_EXPORT_DIR.mkdir(parents=True, exist_ok=True)
LOG_EXPORT_DIR = pathlib.Path("/kaggle/working/cbarr_logs" if pathlib.Path("/kaggle/working").exists() else "/tmp/cbarr_logs")
LOG_EXPORT_DIR.mkdir(parents=True, exist_ok=True)

os.environ["HF_HOME"] = str(HF_CACHE_DIR)
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["CBARR_COLOR"] = "1"
os.environ["PYTHONUNBUFFERED"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
gpu_infos = []
total_vram_gib = 0.0
for idx in range(n_gpus):
    props = torch.cuda.get_device_properties(idx)
    gib = props.total_memory / (1024 ** 3)
    total_vram_gib += gib
    gpu_infos.append(f"GPU{idx}: {props.name} ({gib:.1f} GiB, SM {props.major}.{props.minor})")

disk_temp = shutil.disk_usage(str(TEMP_ROOT)).free / (1024 ** 3)
disk_work = shutil.disk_usage(str(OUT_EXPORT_DIR)).free / (1024 ** 3)
print("=" * 78, flush=True)
print(f"GPUs ({n_gpus})       : {'; '.join(gpu_infos) if gpu_infos else 'NONE'}", flush=True)
print(f"Total VRAM     : {total_vram_gib:.1f} GiB", flush=True)
print(f"Free Disk      : temp={disk_temp:.1f} GiB | working={disk_work:.1f} GiB", flush=True)
print("=" * 78, flush=True)

if n_gpus == 0:
    raise RuntimeError("No CUDA GPU attached! Select Accelerator -> GPU T4 x2 and re-run.")

def _run(cmd, cwd=None, check=True, env=None):
    print(f"$ {' '.join(cmd) if isinstance(cmd, list) else cmd}", flush=True)
    proc = subprocess.run(cmd, cwd=cwd, shell=isinstance(cmd, str), env=env)
    if check and proc.returncode != 0:
        raise RuntimeError(f"Command failed (rc={proc.returncode}): {cmd}")
    return proc.returncode

if not (REPO_DIR / ".git").exists():
    _run(["git", "clone", "--depth", "1", REPO_URL, str(REPO_DIR)])
else:
    _run(["git", "fetch", "origin", "master"], cwd=str(REPO_DIR))
    _run(["git", "checkout", "master"], cwd=str(REPO_DIR))
    _run(["git", "pull", "--rebase", "origin", "master"], cwd=str(REPO_DIR), check=False)

os.chdir(str(REPO_DIR))
_run(["git", "log", "-n", "2", "--oneline"])

# Install runtime dependencies without breaking Kaggle's preinstalled torch/CUDA stack
_run([
    sys.executable, "-m", "pip", "install", "-q", "--upgrade",
    "transformers>=5.26.0", "accelerate", "jinja2>=3.1.6",
    "tiktoken", "xgrammar", "immutabledict", "langdetect", "absl-py",
    "nltk", "datasets", "sympy", "scipy", "scikit-learn",
])
_run([
    sys.executable, "-c",
    "import nltk; nltk.download('punkt', quiet=True); nltk.download('punkt_tab', quiet=True)",
])
try:
    subprocess.run([sys.executable, "scripts/setup_fast_kernels.py", "--mode", "auto"], check=False, timeout=240)
except subprocess.TimeoutExpired:
    print("[Kernels] setup_fast_kernels timed out after 240s; continuing with PyTorch fallback.", flush=True)
_run([sys.executable, "scripts/sync_results.py", "--mode", "unpack", "--out-dir", "outputs"])
_run([sys.executable, "tests/test_review_controls.py"])

_run([
    sys.executable, "-c",
    "import torch, transformers, tiktoken, xgrammar, numpy; "
    "print(f'READY: torch={torch.__version__} transformers={transformers.__version__} numpy={numpy.__version__}')",
])
"""


COMMON_HELPERS_CELL = """
# === Cell 2: Safe Dtype Probe, Prior-Seed Merge & Periodic Kaggle Output Mirror ===
import datetime as dt
import gzip
import json
import math
import os
import pathlib
import shutil
import subprocess
import sys
import tarfile
import threading
import time

os.chdir(str(REPO_DIR))

def _slug(model_id: str) -> str:
    return model_id.replace("/", "__")

def _prune_hf_cache() -> None:
    hub_dir = HF_CACHE_DIR / "hub"
    if hub_dir.is_dir():
        for p in hub_dir.glob("models--*"):
            shutil.rmtree(p, ignore_errors=True)
    free_gb = shutil.disk_usage(str(TEMP_ROOT)).free / (1024 ** 3)
    print(f"[Disk] Pruned HF cache | temp free={free_gb:.1f} GiB", flush=True)

def _probe_safe_dtype(model_id: str, temperature: float, top_p: float, top_k: int, presence_penalty: float) -> str:
    \"\"\"Tests fp16 sampling stability on T4 (SM 7.5); falls back to bf16 if fp16 triggers NaN/overflow.\"\"\"
    import torch
    cc = torch.cuda.get_device_capability(0)
    if cc[0] >= 8:
        return "bf16"
    code = f\"\"\"
import torch
from src.engine import CBARRDualModeEngine
eng = CBARRDualModeEngine(
    model_id={model_id!r},
    device="cuda",
    dtype=torch.float16,
    temperature={temperature!r},
    top_p={top_p!r},
    top_k={top_k!r},
    presence_penalty={presence_penalty!r},
    sampling_seed=42,
    local_files_only=False,
    device_map=None,
)
out = eng.run_direct_non_thinking("What is 2 + 2? Answer briefly.", max_new_tokens=24)
txt = str(out.get("a_final", "")).strip()
assert len(txt) > 0, "empty fp16 direct output"
out2 = eng.run_capped_think_and_anchor("What is 17 * 3? Give the final number.", budget_b=64, anchor_clause="", max_ans_tokens=32, allow_budget_force=True)
txt2 = str(out2.get("a_final", "")).strip()
assert len(txt2) > 0, "empty fp16 think output"
print("FP16_OK:", repr(txt[:40]), "| think:", repr(txt2[:40]))
\"\"\"
    print(f"[DtypeProbe] Testing fp16 sampling stability for {model_id} on SM {cc[0]}.{cc[1]}...", flush=True)
    proc = subprocess.run([sys.executable, "-c", code], cwd=str(REPO_DIR), capture_output=True, text=True)
    if proc.returncode == 0 and "FP16_OK:" in proc.stdout:
        print(f"[DtypeProbe] {model_id} -> fp16 PASSED ({proc.stdout.strip().splitlines()[-1]})", flush=True)
        return "fp16"
    tail = (proc.stderr or proc.stdout).strip().splitlines()[-6:]
    print(f"[DtypeProbe] {model_id} -> fp16 unstable/failed, falling back to bf16. Tail: {tail}", flush=True)
    return "bf16"

def _merge_official_sampling_summaries(prior_json: dict | None, new_json: dict) -> dict:
    \"\"\"Merges prior per_seed summaries (e.g. seeds 42,43 from repo) with newly run seeds and recomputes ddof=1 mean/SD.\"\"\"
    merged_per_seed = {}
    if isinstance(prior_json, dict):
        merged_per_seed.update(prior_json.get("per_seed", {}))
    merged_per_seed.update(new_json.get("per_seed", {}))
    all_seeds = sorted(int(k) for k in merged_per_seed.keys())

    sys_keys = ("b0", "b1b", "b1b_fc", "s1_250", "m2", "m2_adapt")
    metric_map = [
        ("macro_acc", "macro_acc"),
        ("oaa_250", "oaa_250"),
        ("u_005", "u_005"),
        ("mean_t_tot", "mean_t_tot"),
        ("loop_rate", "loop_rate"),
        ("exhaustion_rate", "exh_rate"),
    ]
    agg = {}
    for sk in sys_keys:
        agg[sk] = {}
        for src_k, dst_prefix in metric_map:
            vals = [float(merged_per_seed[str(sd)]["systems"][sk][src_k]) for sd in all_seeds]
            mean_v = sum(vals) / len(vals)
            if len(vals) > 1:
                var_v = sum((x - mean_v) ** 2 for x in vals) / (len(vals) - 1)
                sd_v = math.sqrt(max(0.0, var_v))
            else:
                sd_v = 0.0
            agg[sk][f"{dst_prefix}_mean"] = round(mean_v, 6)
            agg[sk][f"{dst_prefix}_sd"] = round(sd_v, 6)

    out = dict(new_json)
    out["seeds"] = all_seeds
    out["per_seed"] = {str(sd): merged_per_seed[str(sd)] for sd in all_seeds}
    out["aggregate_mean_sd"] = agg
    out["merged_with_prior_repo_seeds"] = bool(prior_json is not None)
    return out

def _export_outputs(model_id: str, bundle_name: str, prior_json: dict | None = None, stage_log: pathlib.Path | None = None, quiet: bool = False) -> None:
    slug = _slug(model_id)
    src_dir = REPO_DIR / "outputs" / slug
    dst_dir = OUT_EXPORT_DIR / slug
    dst_dir.mkdir(parents=True, exist_ok=True)

    # Copy/compress new official_sampling files into /kaggle/working/cbarr_outputs/<slug>/
    raw_json_p = src_dir / "ext_review_official_sampling.json"
    if raw_json_p.is_file():
        shutil.copy2(raw_json_p, dst_dir / "ext_review_official_sampling_raw_new.json")
        try:
            new_data = json.loads(raw_json_p.read_text(encoding="utf-8"))
            merged = _merge_official_sampling_summaries(prior_json, new_data)
            (dst_dir / "ext_review_official_sampling.json").write_text(
                json.dumps(merged, indent=2) + "\\n", encoding="utf-8"
            )
        except Exception as exc:
            print(f"[Export] Merge warning for {model_id}: {exc}", flush=True)

    raw_jsonl_p = src_dir / "ext_review_official_sampling_cache.jsonl"
    if raw_jsonl_p.is_file() and raw_jsonl_p.stat().st_size > 0:
        gz_dst = dst_dir / "ext_review_official_sampling_cache_new.jsonl.gz"
        tmp_gz = dst_dir / ".tmp_cache.jsonl.gz"
        with raw_jsonl_p.open("rb") as fin, gzip.open(tmp_gz, "wb", compresslevel=6) as fout:
            shutil.copyfileobj(fin, fout)
        tmp_gz.replace(gz_dst)

    # Also mirror active shard JSONL files so partial progress survives timeouts
    shard_dir = src_dir / "shards" / "review_official_sampling"
    if shard_dir.is_dir():
        for sh_p in sorted(shard_dir.glob("shard_*.jsonl")):
            if sh_p.is_file() and sh_p.stat().st_size > 0:
                gz_sh = dst_dir / f"{sh_p.stem}.jsonl.gz"
                tmp_sh = dst_dir / f".tmp_{sh_p.stem}.jsonl.gz"
                with sh_p.open("rb") as fin, gzip.open(tmp_sh, "wb", compresslevel=6) as fout:
                    shutil.copyfileobj(fin, fout)
                tmp_sh.replace(gz_sh)

    if stage_log is not None and stage_log.is_file():
        dst_log = LOG_EXPORT_DIR / stage_log.name
        try:
            if stage_log.resolve() != dst_log.resolve():
                shutil.copy2(stage_log, dst_log)
        except Exception as exc:
            print(f"[Export] Log copy skipped ({exc})", flush=True)

    # Refresh single compact downloadable archive in /kaggle/working/
    bundle_path = OUT_EXPORT_DIR.parent / bundle_name
    tmp_bundle = OUT_EXPORT_DIR.parent / f".{bundle_name}.tmp"
    with tarfile.open(tmp_bundle, "w:gz") as tf:
        for p in sorted(OUT_EXPORT_DIR.rglob("*")):
            if p.is_file():
                tf.add(p, arcname=str(p.relative_to(OUT_EXPORT_DIR.parent)))
        for p in sorted(LOG_EXPORT_DIR.rglob("*.log")):
            if p.is_file():
                tf.add(p, arcname=str(p.relative_to(OUT_EXPORT_DIR.parent)))
    tmp_bundle.replace(bundle_path)
    if not quiet:
        print(f"[Export] Updated {bundle_path} ({bundle_path.stat().st_size / 1024:.1f} KB)", flush=True)

def run_stage5_job(
    model_id: str,
    seeds_arg: str,
    *,
    shards: str,
    batch_size: int,
    bundle_name: str,
    temperature: float,
    top_p: float,
    top_k: int,
    presence_penalty: float,
    prior_json: dict | None = None,
    forced_dtype: str | None = None,
) -> int:
    slug = _slug(model_id)
    dtype_choice = forced_dtype if forced_dtype else _probe_safe_dtype(model_id, temperature, top_p, top_k, presence_penalty)
    seed_tag = seeds_arg.replace(",", "_")
    stage_log = LOG_EXPORT_DIR / f"kaggle_s5_{slug}_s{seed_tag}.log"

    cmd = [
        sys.executable, "scripts/ext_review_controls.py",
        "--control", "official_sampling",
        "--model", model_id,
        "--out-dir", "outputs",
        "--dtype", dtype_choice,
        "--shards", str(shards),
        "--seeds", seeds_arg,
        "--batch-size", str(batch_size),
    ]
    print("=" * 78, flush=True)
    print(f">>> STAGE 5 | {model_id} | seeds={seeds_arg} | dtype={dtype_choice} | shards={shards} | B={batch_size}", flush=True)
    print("=" * 78, flush=True)

    stop_ev = threading.Event()
    def _periodic():
        while not stop_ev.wait(120.0):
            try:
                src_dir = REPO_DIR / "outputs" / slug
                sh_dir = src_dir / "shards" / "review_official_sampling"
                counts = []
                if sh_dir.is_dir():
                    for sp in sorted(sh_dir.glob("shard_*.jsonl")):
                        try:
                            n_ln = sum(1 for _ in sp.open("r", encoding="utf-8", errors="ignore"))
                            counts.append(f"{sp.stem}={n_ln}")
                        except Exception:
                            pass
                main_c = src_dir / "ext_review_official_sampling_cache.jsonl"
                if main_c.is_file():
                    try:
                        n_m = sum(1 for _ in main_c.open("r", encoding="utf-8", errors="ignore"))
                        counts.append(f"cache={n_m}")
                    except Exception:
                        pass
                _export_outputs(model_id, bundle_name, prior_json=prior_json, stage_log=stage_log, quiet=True)
                prog = ", ".join(counts) if counts else "warming up"
                print(f"[Progress {time.strftime('%H:%M:%SZ', time.gmtime())}] {model_id} (seeds={seeds_arg}): {prog}", flush=True)
            except Exception as exc:
                print(f"[AutoExport] Non-fatal warning: {exc}", flush=True)

    t_sync = threading.Thread(target=_periodic, daemon=True)
    t_sync.start()
    t0 = time.perf_counter()
    try:
        with stage_log.open("w", encoding="utf-8") as lf:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            assert proc.stdout is not None
            for line in proc.stdout:
                print(line, end="")
                lf.write(line)
            rc = proc.wait()
    finally:
        stop_ev.set()
        t_sync.join(timeout=5.0)

    dur = int(time.perf_counter() - t0)
    print(f"<<< DONE {model_id} seeds={seeds_arg} | rc={rc} | elapsed={dur // 60}m{dur % 60:02d}s", flush=True)
    _export_outputs(model_id, bundle_name, prior_json=prior_json, stage_log=stage_log, quiet=False)
    return rc
"""


def build_fast_notebook() -> dict:
    run_cell = """
# === Cell 3: Run SmolLM3-3B (seeds 43-44) & Qwen3.5-4B (seed 44) across 2x T4 ===
import json
import pathlib

BUNDLE_NAME = "cbarr_kaggle_s5_fast_results.tar.gz"

# Snapshot repo's existing prior-seed summaries BEFORE running new seeds so we auto-merge 3 seeds cleanly!
prior_smol_p = REPO_DIR / "outputs" / "HuggingFaceTB__SmolLM3-3B" / "ext_review_official_sampling.json"
prior_smol = json.loads(prior_smol_p.read_text(encoding="utf-8")) if prior_smol_p.is_file() else None
print(f"[Prior] SmolLM3-3B cached seeds in repo: {prior_smol.get('seeds') if prior_smol else None}", flush=True)

prior_q35_p = REPO_DIR / "outputs" / "Qwen__Qwen3.5-4B" / "ext_review_official_sampling.json"
prior_q35 = json.loads(prior_q35_p.read_text(encoding="utf-8")) if prior_q35_p.is_file() else None
print(f"[Prior] Qwen3.5-4B cached seeds in repo: {prior_q35.get('seeds') if prior_q35 else None}", flush=True)

# 1. SmolLM3-3B: seeds 43 -> 43,44 (2x T4 data-parallel sharded, B=8/GPU)
for s_arg in ("43", "43,44"):
    rc = run_stage5_job(
        "HuggingFaceTB/SmolLM3-3B",
        s_arg,
        shards="auto",
        batch_size=8,
        bundle_name=BUNDLE_NAME,
        temperature=0.6,
        top_p=0.95,
        top_k=0,
        presence_penalty=0.0,
        prior_json=prior_smol,
    )
    if rc != 0:
        print(f"[WARN] SmolLM3-3B seeds={s_arg} exited rc={rc}; continuing...", flush=True)

_prune_hf_cache()

# 2. Qwen3.5-4B: seed 44 (2x T4 data-parallel sharded, B=8/GPU)
rc_q35 = run_stage5_job(
    "Qwen/Qwen3.5-4B",
    "44",
    shards="auto",
    batch_size=8,
    bundle_name=BUNDLE_NAME,
    temperature=1.0,
    top_p=0.95,
    top_k=20,
    presence_penalty=1.5,
    prior_json=prior_q35,
)
_prune_hf_cache()

# Print final merged 3-seed summary tables
print("\\n" + "=" * 78, flush=True)
print("FINAL MERGED 3-SEED OFFICIAL SAMPLING SUMMARIES", flush=True)
print("=" * 78, flush=True)
for m in ("HuggingFaceTB/SmolLM3-3B", "Qwen/Qwen3.5-4B"):
    p = OUT_EXPORT_DIR / _slug(m) / "ext_review_official_sampling.json"
    if p.is_file():
        d = json.loads(p.read_text(encoding="utf-8"))
        print(f"\\n--- {m} | seeds={d.get('seeds')} ---", flush=True)
        for sk, agg in d.get("aggregate_mean_sd", {}).items():
            print(
                f"  {sk:8s}: Macro={100*agg['macro_acc_mean']:.1f}+/-{100*agg['macro_acc_sd']:.1f}% | "
                f"OAA250={100*agg['oaa_250_mean']:.1f}% | U0.05={100*agg['u_005_mean']:.1f}+/-{100*agg['u_005_sd']:.1f}% | "
                f"Tok={agg['mean_t_tot_mean']:.0f} | Loop={100*agg['loop_rate_mean']:.1f}% | Exh={100*agg['exh_rate_mean']:.1f}%",
                flush=True,
            )
"""
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10.0"},
        },
        "cells": [
            _md(
                "# C-BARR Stage 5 Fast Runner (`GPU T4 x2`)\n\n"
                "Completes **`HuggingFaceTB/SmolLM3-3B` (seeds 43–44)** and **`Qwen/Qwen3.5-4B` (seed 44)** "
                "using 2-GPU data-parallel sharding across Kaggle's `GPU T4 x2` (30 GB VRAM), "
                "auto-merges with cached repo seeds (42 / 42–43), and exports compact results to `/kaggle/working/`."
            ),
            _code(COMMON_SETUP_CELL),
            _code(COMMON_HELPERS_CELL),
            _code(run_cell),
        ],
    }


def build_nemotron_notebook() -> dict:
    run_cell = """
# === Cell 3: Run Nemotron-Nano-9B-v2 (seeds 42, 43, 44) across 2x T4 (device_map=auto) ===
import json
import pathlib

BUNDLE_NAME = "cbarr_kaggle_s5_nemotron_results.tar.gz"
MODEL_ID = "nvidia/NVIDIA-Nemotron-Nano-9B-v2"

# Run cumulative seeds 42 -> 42,43 -> 42,43,44 so every finished seed is safely exported to /kaggle/working!
for s_arg in ("42", "42,43", "42,43,44"):
    rc = run_stage5_job(
        MODEL_ID,
        s_arg,
        shards="1",          # Single worker sharding 9B weights across both T4s via device_map="auto"
        batch_size=4,        # Safe for 2x15 GiB T4 with automatic OOM halving inside batch_decode_raw
        bundle_name=BUNDLE_NAME,
        temperature=0.6,
        top_p=0.95,
        top_k=20,
        presence_penalty=0.0,
        prior_json=None,
    )
    if rc != 0:
        print(f"[WARN] Nemotron-9B seeds={s_arg} exited rc={rc}; stopping loop to preserve completed seeds.", flush=True)
        break

_prune_hf_cache()

p = OUT_EXPORT_DIR / _slug(MODEL_ID) / "ext_review_official_sampling.json"
if p.is_file():
    d = json.loads(p.read_text(encoding="utf-8"))
    print("\\n" + "=" * 78, flush=True)
    print(f"FINAL NEMOTRON-9B OFFICIAL SAMPLING SUMMARY | seeds={d.get('seeds')}", flush=True)
    print("=" * 78, flush=True)
    for sk, agg in d.get("aggregate_mean_sd", {}).items():
        print(
            f"  {sk:8s}: Macro={100*agg['macro_acc_mean']:.1f}+/-{100*agg['macro_acc_sd']:.1f}% | "
            f"OAA250={100*agg['oaa_250_mean']:.1f}% | U0.05={100*agg['u_005_mean']:.1f}+/-{100*agg['u_005_sd']:.1f}% | "
            f"Tok={agg['mean_t_tot_mean']:.0f} | Loop={100*agg['loop_rate_mean']:.1f}% | Exh={100*agg['exh_rate_mean']:.1f}%",
            flush=True,
        )
"""
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10.0"},
        },
        "cells": [
            _md(
                "# C-BARR Stage 5 Nemotron-9B Runner (`GPU T4 x2`)\n\n"
                "Completes **`nvidia/NVIDIA-Nemotron-Nano-9B-v2` (seeds 42–44)** "
                "sharded cleanly across Kaggle's `GPU T4 x2` (30 GB VRAM via `device_map=\"auto\"`), "
                "checkpointing every completed seed and every 5 minutes to `/kaggle/working/`."
            ),
            _code(COMMON_SETUP_CELL),
            _code(COMMON_HELPERS_CELL),
            _code(run_cell),
        ],
    }


def build_nemotron_s43_resume_notebook() -> dict:
    run_cell = """
# === Cell 3: Resume Nemotron-Nano-9B-v2 Seed 43 (162 remaining items from 288/450 cache) ===
import gzip
import json
import pathlib
import shutil

BUNDLE_NAME = "cbarr_kaggle_s5_nemotron_s43_results.tar.gz"
MODEL_ID = "nvidia/NVIDIA-Nemotron-Nano-9B-v2"
slug = _slug(MODEL_ID)
model_dir = REPO_DIR / "outputs" / slug

# Decompress repo's 738-row cache (450 seed 42 + 288 seed 43) into .jsonl BEFORE running so append+summarize sees all 900 rows!
gz_p = model_dir / "ext_review_official_sampling_cache.jsonl.gz"
raw_p = model_dir / "ext_review_official_sampling_cache.jsonl"
if gz_p.is_file() and (not raw_p.is_file() or raw_p.stat().st_size == 0):
    with gzip.open(gz_p, "rb") as fin, raw_p.open("wb") as fout:
        shutil.copyfileobj(fin, fout)
n_pre = sum(1 for _ in raw_p.open("r", encoding="utf-8")) if raw_p.is_file() else 0
print(f"[Resume] Unpacked Nemotron cache: {n_pre} pre-cached rows (expect 738 = 450 s42 + 288 s43)", flush=True)

rc = run_stage5_job(
    MODEL_ID,
    "42,43",
    shards="1",
    batch_size=4,
    bundle_name=BUNDLE_NAME,
    temperature=0.6,
    top_p=0.95,
    top_k=20,
    presence_penalty=0.0,
    prior_json=None,
    forced_dtype="fp16",
)
_prune_hf_cache()

p = OUT_EXPORT_DIR / slug / "ext_review_official_sampling.json"
if p.is_file():
    d = json.loads(p.read_text(encoding="utf-8"))
    print("\\n" + "=" * 78, flush=True)
    print(f"NEMOTRON-9B SEEDS [42, 43] COMPLETE SUMMARY | seeds={d.get('seeds')} | rc={rc}", flush=True)
    print("=" * 78, flush=True)
    for sk, agg in d.get("aggregate_mean_sd", {}).items():
        print(
            f"  {sk:8s}: Macro={100*agg['macro_acc_mean']:.1f}+/-{100*agg['macro_acc_sd']:.1f}% | "
            f"OAA250={100*agg['oaa_250_mean']:.1f}% | U0.05={100*agg['u_005_mean']:.1f}+/-{100*agg['u_005_sd']:.1f}% | "
            f"Tok={agg['mean_t_tot_mean']:.0f} | Loop={100*agg['loop_rate_mean']:.1f}% | Exh={100*agg['exh_rate_mean']:.1f}%",
            flush=True,
        )
"""
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10.0"},
        },
        "cells": [
            _md(
                "# C-BARR Stage 5 Nemotron-9B Seed 43 Resume (`GPU T4 x2`)\n\n"
                "Unpacks the 738-row cached checkpoint (450 seed 42 + 288 seed 43) and completes the remaining **162 items of seed 43** (~2.2 hours) in `fp16` across `2× T4`."
            ),
            _code(COMMON_SETUP_CELL),
            _code(COMMON_HELPERS_CELL),
            _code(run_cell),
        ],
    }


def build_nemotron_s44_notebook() -> dict:
    run_cell = """
# === Cell 3: Run Nemotron-Nano-9B-v2 Seed 44 (450 items, ~6.5h on 2x T4 fp16) ===
import json
import pathlib

BUNDLE_NAME = "cbarr_kaggle_s5_nemotron_s44_results.tar.gz"
MODEL_ID = "nvidia/NVIDIA-Nemotron-Nano-9B-v2"
slug = _slug(MODEL_ID)
model_dir = REPO_DIR / "outputs" / slug

# Remove repo's s42/s43 .jsonl.gz cache locally in /kaggle/temp so seed 44 writes a clean standalone seed-44 JSON + cache
for cname in ("ext_review_official_sampling_cache.jsonl", "ext_review_official_sampling_cache.jsonl.gz"):
    cp = model_dir / cname
    if cp.is_file():
        cp.unlink()

rc = run_stage5_job(
    MODEL_ID,
    "44",
    shards="1",
    batch_size=4,
    bundle_name=BUNDLE_NAME,
    temperature=0.6,
    top_p=0.95,
    top_k=20,
    presence_penalty=0.0,
    prior_json=None,
    forced_dtype="fp16",
)
_prune_hf_cache()

p = OUT_EXPORT_DIR / slug / "ext_review_official_sampling.json"
if p.is_file():
    d = json.loads(p.read_text(encoding="utf-8"))
    print("\\n" + "=" * 78, flush=True)
    print(f"NEMOTRON-9B SEED 44 COMPLETE SUMMARY | seeds={d.get('seeds')} | rc={rc}", flush=True)
    print("=" * 78, flush=True)
    for sk, agg in d.get("aggregate_mean_sd", {}).items():
        print(
            f"  {sk:8s}: Macro={100*agg['macro_acc_mean']:.1f}% | "
            f"OAA250={100*agg['oaa_250_mean']:.1f}% | U0.05={100*agg['u_005_mean']:.1f}% | "
            f"Tok={agg['mean_t_tot_mean']:.0f} | Loop={100*agg['loop_rate_mean']:.1f}% | Exh={100*agg['exh_rate_mean']:.1f}%",
            flush=True,
        )
"""
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10.0"},
        },
        "cells": [
            _md(
                "# C-BARR Stage 5 Nemotron-9B Seed 44 (`GPU T4 x2`)\n\n"
                "Runs standalone **seed 44 (`450` items, ~6.5 hours)** for `nvidia/NVIDIA-Nemotron-Nano-9B-v2` in `fp16` across `2× T4`."
            ),
            _code(COMMON_SETUP_CELL),
            _code(COMMON_HELPERS_CELL),
            _code(run_cell),
        ],
    }


def main() -> None:
    out_dir = REPO_ROOT / "notebooks"
    out_dir.mkdir(parents=True, exist_ok=True)
    targets = [
        (out_dir / "C_BARR_Kaggle_S5_Fast_T4x2.ipynb", build_fast_notebook()),
        (out_dir / "C_BARR_Kaggle_S5_Nemotron_T4x2.ipynb", build_nemotron_notebook()),
        (out_dir / "C_BARR_Kaggle_S5_Nemotron_S43_T4x2.ipynb", build_nemotron_s43_resume_notebook()),
        (out_dir / "C_BARR_Kaggle_S5_Nemotron_S44_T4x2.ipynb", build_nemotron_s44_notebook()),
    ]
    for path, nb in targets:
        path.write_text(json.dumps(nb, indent=2) + "\n", encoding="utf-8")
        print(f"[build_kaggle_s5_notebooks] Wrote {path} ({len(nb['cells'])} cells, AST verified)")


if __name__ == "__main__":
    main()
