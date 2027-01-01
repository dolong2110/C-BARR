#!/usr/bin/env python3
"""Generates notebooks/C_BARR_Review_Controls_Colab.ipynb for Google Colab Pro & Kaggle."""

from __future__ import annotations

import ast
import json
import pathlib

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT_PATH = REPO_ROOT / "notebooks" / "C_BARR_Review_Controls_Colab.ipynb"


def _md_cell(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [ln + "\n" for ln in text.strip("\n").splitlines()],
    }


def _code_cell(code: str) -> dict:
    src = code.strip("\n")
    ast.parse(src)
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [ln + "\n" for ln in src.splitlines()],
    }


def build_review_controls_notebook() -> dict:
    cells = [
        _md_cell(
            """
# C-BARR External-Review GPU Controls — Google Colab Pro / Kaggle Runner (`v0.9.23`)

Runs the 5 GPU-backed external-review controls (`scripts/ext_review_controls.py`) with:
- **Colab Pro GPU auto-tuning**: prioritizes `Qwen/Qwen4-35B-A3B-FP8` **first** on **A100 40/80 GB** or **H100 80 GB** (auto-enabling `CBARR_OFFLOAD_PLE_CPU=1` on 40–48 GB GPUs), and runs all 5 non-Qwen4 models smoothly on **L4 24 GB** or **Kaggle `2× T4`**.
- **Zero-loss Google Drive checkpointing**: mirrors every completed JSONL cache, JSON summary, and log into `MyDrive/C-BARR_ReviewControls/` after every model/stage, and merges prior caches on reconnect.
- **Optional automatic GitHub push**: add `GITHUB_TOKEN` to Colab Secrets to auto-push compressed caches directly to `dolong2110/C-BARR`.
- **Automatic HF disk pruning**: stores weights in local `/content/hf_cache` (or `/kaggle/temp/hf_cache`) and prunes weights between models.

> **Recommended Colab Pro Runtime:** *Runtime → Change runtime type →* **A100 GPU** (or **H100** / **L4**) with **High-RAM** enabled, then *Runtime → Run all*.
"""
        ),
        _code_cell(
            """
# === Cell 1: Configuration & Hardware Auto-Detection ===
import os
import pathlib
import shutil
import torch

# Editable run controls ("remaining" runs everything not yet completed across the suite!)
STAGES = "remaining"         # "remaining" (auto-skips already cached S1/S2/S4), "1,2,4,3,5", or "all"
MODELS_OVERRIDE = ""         # Leave empty for automatic GPU-VRAM-matched roster, or space-separated model IDs
SEEDS = "42,43,44"           # Seeds for Stage 5 (official_sampling)
BATCH_SIZE = "auto"          # Fast HF batching ("auto" -> 8-32 depending on VRAM & model)
ALPHA_BATCH_SIZE = "auto"    # Shared-prefill lockstep alpha batching for Stage 3/4 ("auto" -> 3-5)
AUTO_PRUNE_HF_AFTER_MODEL = True
AUTO_PUSH_GITHUB = True      # Automatically pushes to GitHub if GITHUB_TOKEN secret is set
DRIVE_BACKUP_DIR = "/content/drive/MyDrive/C-BARR_ReviewControls"
REPO_URL = "https://github.com/dolong2110/C-BARR.git"

IS_COLAB = pathlib.Path("/content").exists() and ("COLAB_GPU" in os.environ or "COLAB_RELEASE_TAG" in os.environ)
IS_KAGGLE = "KAGGLE_KERNEL_RUN_TYPE" in os.environ or pathlib.Path("/kaggle/working").exists()
WORKSPACE_ROOT = pathlib.Path("/content" if IS_COLAB else ("/kaggle/working" if IS_KAGGLE else "."))
REPO_DIR = WORKSPACE_ROOT / "C-BARR"
HF_CACHE_DIR = pathlib.Path("/content/hf_cache" if IS_COLAB else ("/kaggle/temp/hf_cache" if IS_KAGGLE else "/tmp/cbarr_hf_cache"))
HF_CACHE_DIR.mkdir(parents=True, exist_ok=True)

os.environ["HF_HOME"] = str(HF_CACHE_DIR)
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["CBARR_COLOR"] = "1"
os.environ["PYTHONUNBUFFERED"] = "1"

n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
gpu_infos = []
total_vram_gib = 0.0
max_single_vram_gib = 0.0
min_sm = (0, 0)
for idx in range(n_gpus):
    props = torch.cuda.get_device_properties(idx)
    gib = props.total_memory / (1024 ** 3)
    sm = (props.major, props.minor)
    total_vram_gib += gib
    max_single_vram_gib = max(max_single_vram_gib, gib)
    min_sm = sm if idx == 0 else min(min_sm, sm)
    gpu_infos.append(f"GPU{idx}: {props.name} ({gib:.1f} GiB, SM {sm[0]}.{sm[1]})")

disk_free_gib = shutil.disk_usage(str(HF_CACHE_DIR)).free / (1024 ** 3)
print("=" * 78)
print(f"Platform   : {'Google Colab' if IS_COLAB else ('Kaggle' if IS_KAGGLE else 'Linux')}")
print(f"GPUs ({n_gpus})   : {'; '.join(gpu_infos) if gpu_infos else 'NONE (CPU ONLY — please select a GPU runtime!)'}")
print(f"Total VRAM : {total_vram_gib:.1f} GiB | Local Disk Free: {disk_free_gib:.1f} GiB")
print(f"HF_HOME    : {HF_CACHE_DIR}")
print(f"Stages     : {STAGES}")

if n_gpus == 0:
    raise RuntimeError("No CUDA GPU detected! Go to Runtime -> Change runtime type -> select A100 / H100 / L4 / T4 GPU.")

if MODELS_OVERRIDE.strip():
    ACTIVE_MODELS = [m.strip() for m in MODELS_OVERRIDE.split() if m.strip()]
else:
    can_run_qwen4 = ((min_sm >= (8, 9)) and (total_vram_gib >= 36.0)) or (total_vram_gib >= 72.0)
    can_run_9b = total_vram_gib >= 20.0
    if can_run_qwen4:
        # Prioritize Qwen4 FIRST while premium A100/H100 runtime is active
        ACTIVE_MODELS = [
            "Qwen/Qwen4-35B-A3B-FP8",
            "Qwen/Qwen3.5-4B",
            "Qwen/Qwen3-4B",
            "HuggingFaceTB/SmolLM3-3B",
            "nvidia/NVIDIA-Nemotron-Nano-9B-v2",
            "Qwen/Qwen3.5-9B",
        ]
    elif can_run_9b:
        ACTIVE_MODELS = [
            "HuggingFaceTB/SmolLM3-3B",
            "Qwen/Qwen3-4B",
            "Qwen/Qwen3.5-4B",
            "nvidia/NVIDIA-Nemotron-Nano-9B-v2",
            "Qwen/Qwen3.5-9B",
        ]
        print("[INFO] VRAM < 36 GiB -> skipping Qwen/Qwen4-35B-A3B-FP8 (run Qwen4 on an A100/H100 runtime).")
    else:
        ACTIVE_MODELS = [
            "HuggingFaceTB/SmolLM3-3B",
            "Qwen/Qwen3-4B",
            "Qwen/Qwen3.5-4B",
        ]
        print("[INFO] VRAM < 20 GiB -> running 3B/4B models only (switch to L4/A100 for 9B/Qwen4).")

print("Roster     :", ACTIVE_MODELS)
print("=" * 78)
"""
        ),
        _code_cell(
            """
# === Cell 2: Mount Google Drive (Crash-Safe Backup) & Load Optional Secrets ===
import os
import pathlib

DRIVE_READY = False
DRIVE_OUT_DIR = None
DRIVE_LOG_DIR = None

if IS_COLAB:
    try:
        if not pathlib.Path("/content/drive/MyDrive").is_dir():
            from google.colab import drive
            drive.mount("/content/drive", force_remount=False)
        base_drive = pathlib.Path(DRIVE_BACKUP_DIR)
        DRIVE_OUT_DIR = base_drive / "outputs"
        DRIVE_LOG_DIR = base_drive / "logs"
        DRIVE_OUT_DIR.mkdir(parents=True, exist_ok=True)
        DRIVE_LOG_DIR.mkdir(parents=True, exist_ok=True)
        DRIVE_READY = True
        print(f"[Drive] Mounted & ready -> {base_drive}")
    except Exception as exc:
        DRIVE_READY = False
        print(f"[Drive] Mount unavailable ({type(exc).__name__}: {exc}) -> continuing with local /content/cbarr_review_controls_bundle.tar.gz checkpoints.")
else:
    print("[Drive] Non-Colab runtime detected; skipping Google Drive mount.")

def _get_secret(name: str) -> str:
    val = os.environ.get(name, "").strip()
    if val:
        return val
    if IS_COLAB:
        try:
            from google.colab import userdata
            s = userdata.get(name)
            return str(s).strip() if s else ""
        except Exception:
            return ""
    if IS_KAGGLE:
        try:
            from kaggle_secrets import UserSecretsClient
            s = UserSecretsClient().get_secret(name)
            return str(s).strip() if s else ""
        except Exception:
            return ""
    return ""

GITHUB_TOKEN = _get_secret("GITHUB_TOKEN")
HF_TOKEN = _get_secret("HF_TOKEN")
if GITHUB_TOKEN:
    os.environ["GITHUB_TOKEN"] = GITHUB_TOKEN
    print("[Auth] GITHUB_TOKEN loaded (GitHub auto-push ENABLED).")
else:
    print("[Auth] GITHUB_TOKEN not set -> results will be saved safely to Google Drive (no GitHub push needed).")
if HF_TOKEN:
    os.environ["HF_TOKEN"] = HF_TOKEN
    print("[Auth] HF_TOKEN loaded.")
"""
        ),
        _code_cell(
            """
# === Cell 3: Clone/Update C-BARR & Provision Dependencies + Fast DeltaNet Kernels ===
import os
import subprocess
import sys

def _run(cmd, cwd=None, check=True):
    print(f"$ {' '.join(cmd) if isinstance(cmd, list) else cmd}")
    proc = subprocess.run(cmd, cwd=cwd, shell=isinstance(cmd, str))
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
print(f"[Repo] Active dir: {os.getcwd()}")
_run(["git", "log", "-n", "2", "--oneline"])

# Install required packages WITHOUT downgrading Colab's preinstalled torch/numpy
_run([
    sys.executable, "-m", "pip", "install", "-q", "--upgrade",
    "transformers>=5.26.0", "accelerate", "jinja2>=3.1.6",
    "tiktoken", "xgrammar", "immutabledict", "langdetect", "absl-py",
    "nltk", "datasets", "sympy", "scipy", "scikit-learn",
])

# Ensure matplotlib is ABI-compatible with installed numpy
rc_mpl = subprocess.run([sys.executable, "-c", "import numpy, matplotlib.pyplot"], capture_output=True).returncode
if rc_mpl != 0:
    _run([sys.executable, "-m", "pip", "install", "-q", "--upgrade", "matplotlib"])

# Download NLTK tokenizers needed by IFEval grader
_run([
    sys.executable, "-c",
    "import nltk; nltk.download('punkt', quiet=True); nltk.download('punkt_tab', quiet=True)",
])

# Provision fast DeltaNet kernels (flash-linear-attention + causal-conv1d) if supported by GPU
_run([sys.executable, "scripts/setup_fast_kernels.py", "--mode", "auto"], check=False)

# Quick import sanity check
_run([
    sys.executable, "-c",
    "import torch, transformers, tiktoken, xgrammar, numpy, matplotlib; "
    "print(f'OK: torch={torch.__version__} transformers={transformers.__version__} numpy={numpy.__version__}')",
])
"""
        ),
        _code_cell(
            """
# === Cell 4: Unpack Repo Caches & Merge Any Existing Google Drive Checkpoints ===
import json
import pathlib
import shutil
import subprocess
import sys

os.chdir(str(REPO_DIR))

# 1. Unpack repo's gzipped caches so Stage 1-3 reuse frozen t_think traces
subprocess.run([sys.executable, "scripts/sync_results.py", "--mode", "unpack", "--out-dir", "outputs"], check=True)
subprocess.run([sys.executable, "tests/test_review_controls.py"], check=True)

# 2. Restore & merge any prior review-control caches from Google Drive
def merge_jsonl_files(src: pathlib.Path, dst: pathlib.Path) -> int:
    seen = set()
    existing_lines = []
    if dst.is_file():
        for ln in dst.read_text(encoding="utf-8").splitlines():
            s = ln.strip()
            if not s:
                continue
            try:
                k = str(json.loads(s)["key"])
            except Exception:
                continue
            if k not in seen:
                seen.add(k)
                existing_lines.append(s)
    added = 0
    for ln in src.read_text(encoding="utf-8").splitlines():
        s = ln.strip()
        if not s:
            continue
        try:
            k = str(json.loads(s)["key"])
        except Exception:
            continue
        if k not in seen:
            seen.add(k)
            existing_lines.append(s)
            added += 1
    if added > 0:
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text("\\n".join(existing_lines) + "\\n", encoding="utf-8")
    return added

if DRIVE_READY and DRIVE_OUT_DIR is not None and DRIVE_OUT_DIR.exists():
    restored_files = 0
    merged_rows = 0
    for src_f in DRIVE_OUT_DIR.rglob("ext_review_*"):
        if not src_f.is_file():
            continue
        rel = src_f.relative_to(DRIVE_OUT_DIR)
        dst_f = REPO_DIR / "outputs" / rel
        if src_f.suffix == ".jsonl":
            merged_rows += merge_jsonl_files(src_f, dst_f)
            restored_files += 1
        elif src_f.suffix == ".json" and not dst_f.exists():
            dst_f.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_f, dst_f)
            restored_files += 1
    print(f"[Resume] Checked Drive backups: {restored_files} file(s), merged {merged_rows} cached row(s).")
else:
    print("[Resume] No prior Drive backup directory to restore.")
"""
        ),
        _code_cell(
            """
# === Cell 5: Execute Remaining GPU Review Controls (Fast Batched + Periodic Drive Sync) ===
import datetime as dt
import os
import pathlib
import shutil
import subprocess
import sys
import threading
import time

os.chdir(str(REPO_DIR))

RUN_ID = f"colab_rc_{dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
LOG_DIR = REPO_DIR / "outputs" / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)
TIMINGS_FILE = LOG_DIR / f"review_controls_{RUN_ID}_timings.tsv"
TIMINGS_FILE.write_text("", encoding="utf-8")

STAGE_MAP = {
    "1": "forced_close_b1b",
    "2": "counterfactual_controls",
    "3": "surgery_retention",
    "4": "strict341_alpha",
    "5": "official_sampling",
}
HYBRID_TOKENS = ("qwen3.5", "qwen4", "nemotron")
SEED_LIST = [s.strip() for s in SEEDS.split(",") if s.strip()] or ["42", "43", "44"]
CUMULATIVE_SEEDS = [",".join(SEED_LIST[:i]) for i in range(1, len(SEED_LIST) + 1)]

def _slug(m: str) -> str:
    return m.replace("/", "__")

def _backup_model_to_drive(model_id: str, stage_log: pathlib.Path | None = None, quiet: bool = False) -> None:
    import tarfile
    # Always refresh compact local bundle in /content so results are downloadable even if Drive mount fails
    bundle_path = WORKSPACE_ROOT / "cbarr_review_controls_bundle.tar.gz"
    tmp_bundle = WORKSPACE_ROOT / ".cbarr_review_controls_bundle.tar.gz.tmp"
    try:
        with tarfile.open(tmp_bundle, "w:gz") as tf:
            for p in sorted((REPO_DIR / "outputs").glob("*/ext_review_*.json*")):
                if p.is_file() and not p.name.endswith(".gz"):
                    tf.add(p, arcname=str(p.relative_to(REPO_DIR)))
        tmp_bundle.replace(bundle_path)
    except Exception:
        pass
    if not DRIVE_READY or DRIVE_OUT_DIR is None:
        if not quiet:
            print(f"[Local Backup] Updated {bundle_path} ({bundle_path.stat().st_size / 1024:.1f} KB)", flush=True)
        return
    slug = _slug(model_id)
    src_dir = REPO_DIR / "outputs" / slug
    dst_dir = DRIVE_OUT_DIR / slug
    dst_dir.mkdir(parents=True, exist_ok=True)
    n_copied = 0
    for f in src_dir.glob("ext_review_*"):
        if f.is_file():
            try:
                shutil.copy2(f, dst_dir / f.name)
                n_copied += 1
            except Exception:
                pass
    if stage_log is not None and stage_log.is_file() and DRIVE_LOG_DIR is not None:
        try:
            shutil.copy2(stage_log, DRIVE_LOG_DIR / stage_log.name)
        except Exception:
            pass
    for top_f in ("EXPERIMENT_LOG.md", "outputs/experiment_history.jsonl"):
        p = REPO_DIR / top_f
        if p.is_file():
            try:
                shutil.copy2(p, pathlib.Path(DRIVE_BACKUP_DIR) / p.name)
            except Exception:
                pass
    if not quiet:
        print(f"[Drive Backup] Synced {n_copied} file(s) for {model_id} -> {dst_dir}", flush=True)

def _prune_hf_model_cache() -> None:
    hub_dir = HF_CACHE_DIR / "hub"
    if hub_dir.is_dir():
        for p in hub_dir.glob("models--*"):
            shutil.rmtree(p, ignore_errors=True)
    free_gb = shutil.disk_usage(str(HF_CACHE_DIR)).free / (1024 ** 3)
    print(f"[Disk] Pruned HF model weights cache | Free local disk: {free_gb:.1f} GiB", flush=True)

# Build prioritized job plan (S1/S2/S4 all 5 models + S3 Qwen3.5-4B/Nemotron + S5 Qwen3-4B + Q3.5-4B s42/43 + SmolLM3 s42 DONE!)
JOB_PLAN: list[tuple[str, str, str, str]] = []
if STAGES.strip().lower() == "remaining" and not MODELS_OVERRIDE.strip():
    can_run_qwen4_now = ((min_sm >= (8, 9)) and (total_vram_gib >= 36.0)) or (total_vram_gib >= 72.0)
    if can_run_qwen4_now:
        # G4 (96GB SM12) / H100 (80GB SM9) / A100-80GB: finish ALL Qwen4 controls FIRST, then remaining Stage 5!
        for st in ("1", "4", "2", "3"):
            JOB_PLAN.append(("Qwen/Qwen4-35B-A3B-FP8", st, STAGE_MAP[st], SEEDS))
        for s_arg in ("43", "43,44"):
            JOB_PLAN.append(("HuggingFaceTB/SmolLM3-3B", "5", STAGE_MAP["5"], s_arg))
        JOB_PLAN.append(("Qwen/Qwen3.5-4B", "5", STAGE_MAP["5"], "44"))
        for s_arg in CUMULATIVE_SEEDS:
            JOB_PLAN.append(("nvidia/NVIDIA-Nemotron-Nano-9B-v2", "5", STAGE_MAP["5"], s_arg))
    elif total_vram_gib >= 36.0:
        # A100-40GB (SM 8.0 dequantizes FP8 -> ~70GB BF16, so skip Qwen4!) -> fly through remaining Stage 5 at B=16-32!
        print("[INFO] SM < 8.9 with < 72 GiB VRAM (e.g., A100-40GB) -> skipping Qwen4-FP8 to avoid BF16 OOM; running remaining Stage 5 fast.")
        for s_arg in ("43", "43,44"):
            JOB_PLAN.append(("HuggingFaceTB/SmolLM3-3B", "5", STAGE_MAP["5"], s_arg))
        JOB_PLAN.append(("Qwen/Qwen3.5-4B", "5", STAGE_MAP["5"], "44"))
        for s_arg in CUMULATIVE_SEEDS:
            JOB_PLAN.append(("nvidia/NVIDIA-Nemotron-Nano-9B-v2", "5", STAGE_MAP["5"], s_arg))
    elif total_vram_gib >= 20.0:
        # L4 (22 GiB): finish remaining SmolLM3-3B seeds 43-44 + Qwen3.5-4B seed 44
        for s_arg in ("43", "43,44"):
            JOB_PLAN.append(("HuggingFaceTB/SmolLM3-3B", "5", STAGE_MAP["5"], s_arg))
        JOB_PLAN.append(("Qwen/Qwen3.5-4B", "5", STAGE_MAP["5"], "44"))
    else:
        # T4 (14.6 GiB): finish remaining SmolLM3-3B seeds 43-44 only
        for s_arg in ("43", "43,44"):
            JOB_PLAN.append(("HuggingFaceTB/SmolLM3-3B", "5", STAGE_MAP["5"], s_arg))
else:
    if STAGES.strip().lower() in ("all", "remaining"):
        stage_order = ["1", "4", "2", "3", "5"]
    else:
        stage_order = [s.strip() for s in STAGES.split(",") if s.strip() in STAGE_MAP]
    for model_id in ACTIVE_MODELS:
        low_m = model_id.lower()
        is_hybrid = any(tok in low_m for tok in HYBRID_TOKENS)
        is_q35_9b = "qwen3.5-9b" in low_m
        for st in stage_order:
            if is_q35_9b and st != "1":
                continue
            if st in ("3", "4") and not is_hybrid:
                continue
            if st == "5":
                for s_arg in CUMULATIVE_SEEDS:
                    JOB_PLAN.append((model_id, st, STAGE_MAP[st], s_arg))
            else:
                JOB_PLAN.append((model_id, st, STAGE_MAP[st], SEEDS))

print(f"[Plan] {len(JOB_PLAN)} fast batched job(s) queued (batch_size={BATCH_SIZE}, alpha_batch={ALPHA_BATCH_SIZE}):", flush=True)
for idx_j, (m_j, st_j, c_j, sd_j) in enumerate(JOB_PLAN, 1):
    print(f"  {idx_j:2d}. {m_j} :: Stage {st_j} ({c_j}) [seeds={sd_j}]", flush=True)

for j_idx, (model_id, st, ctrl, seeds_arg) in enumerate(JOB_PLAN, 1):
    low_m = model_id.lower()
    is_q4 = "qwen4" in low_m
    slug = _slug(model_id)
    seed_tag = seeds_arg.replace(",", "_")

    env = os.environ.copy()
    if is_q4 and (total_vram_gib < 65.0 or min_sm < (8, 9)):
        env["CBARR_OFFLOAD_PLE_CPU"] = "1"
        print(f"[Qwen4] Enabling CBARR_OFFLOAD_PLE_CPU=1 (VRAM={total_vram_gib:.1f} GiB, SM={min_sm})", flush=True)
    else:
        env.pop("CBARR_OFFLOAD_PLE_CPU", None)

    stage_log = LOG_DIR / f"review_controls_{RUN_ID}_s{st}_{ctrl}_{slug}_s{seed_tag}.log"
    cmd = [
        sys.executable, "scripts/ext_review_controls.py",
        "--control", ctrl,
        "--model", model_id,
        "--out-dir", "outputs",
        "--dtype", "auto",
        "--shards", "auto",
        "--seeds", seeds_arg,
        "--batch-size", str(BATCH_SIZE),
        "--alpha-batch-size", str(ALPHA_BATCH_SIZE),
    ]
    print("=" * 78, flush=True)
    print(f">>> [{j_idx}/{len(JOB_PLAN)}] Stage {st} ({ctrl}) | {model_id} | seeds={seeds_arg}", flush=True)
    print("=" * 78, flush=True)

    stop_sync = threading.Event()
    def _periodic_sync(mid: str = model_id, slog: pathlib.Path = stage_log, ev: threading.Event = stop_sync) -> None:
        while not ev.wait(300.0):
            _backup_model_to_drive(mid, slog, quiet=True)
            print(f"[Drive AutoSync] Flushed checkpoint for {mid} ({time.strftime('%H:%M:%SZ', time.gmtime())})", flush=True)

    sync_thread = threading.Thread(target=_periodic_sync, daemon=True)
    sync_thread.start()

    t0 = time.perf_counter()
    try:
        with stage_log.open("w", encoding="utf-8") as lf:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
            assert proc.stdout is not None
            for line in proc.stdout:
                print(line, end="")
                lf.write(line)
            rc = proc.wait()
    finally:
        stop_sync.set()
        sync_thread.join(timeout=5.0)

    dur = int(time.perf_counter() - t0)
    status = "PASS" if rc == 0 else "FAIL"
    with TIMINGS_FILE.open("a", encoding="utf-8") as tf:
        tf.write(f"Stage{st}_{ctrl}_{slug}_s{seed_tag}\\t{status}\\t{dur}\\n")

    subprocess.run([
        sys.executable, "scripts/log_experiment.py",
        "--run-id", RUN_ID,
        "--status", "RUNNING" if rc == 0 else "FAILED",
        "--command", f"colab_notebook stages={STAGES} batch={BATCH_SIZE}",
        "--out-dir", "outputs",
        "--timings-file", str(TIMINGS_FILE),
        "--log-file", str(stage_log),
        "--loop-name", f"Colab-S{st}:{ctrl}:{slug}:s{seed_tag}",
        "--notes", f"{status} {ctrl} ({seeds_arg}) on {model_id} in {dur}s",
        "--upsert",
    ], check=False)

    _backup_model_to_drive(model_id, stage_log)

    # Always print full compact JSON summary so results survive even if Drive is unmounted and VM recycles
    import json as _json
    for _sp in sorted((REPO_DIR / "outputs" / slug).glob(f"ext_review_*{ctrl.split('_')[0]}*.json")):
        if _sp.is_file():
            try:
                _payload = _json.loads(_sp.read_text(encoding="utf-8"))
                print(f"[SUMMARY_JSON:{_sp.name}] " + _json.dumps(_payload, separators=(",", ":")), flush=True)
            except Exception:
                pass

    if rc != 0:
        raise RuntimeError(f"Stage {st} ({ctrl}) failed on {model_id} (rc={rc}). See {stage_log}")

    if AUTO_PUSH_GITHUB and os.environ.get("GITHUB_TOKEN"):
        subprocess.run([
            sys.executable, "scripts/sync_results.py",
            "--mode", "push",
            "--out-dir", "outputs",
            "--models", model_id,
            "--label", f"colab-s{st}-{slug}-{RUN_ID}",
            "--git-push",
        ], check=False)

    next_model = JOB_PLAN[j_idx][0] if j_idx < len(JOB_PLAN) else ""
    if AUTO_PRUNE_HF_AFTER_MODEL and next_model and next_model != model_id:
        _prune_hf_model_cache()

subprocess.run([
    sys.executable, "scripts/log_experiment.py",
    "--run-id", RUN_ID,
    "--status", "PASSED",
    "--command", f"colab_notebook stages={STAGES} batch={BATCH_SIZE}",
    "--out-dir", "outputs",
    "--timings-file", str(TIMINGS_FILE),
    "--loop-name", "Colab-ReviewControls-Complete",
    "--notes", f"Completed {len(JOB_PLAN)} fast batched jobs (stages={STAGES})",
    "--upsert",
], check=False)
print(">>> ALL REQUESTED REVIEW CONTROL STAGES COMPLETE!")
"""
        ),
        _code_cell(
            """
# === Cell 6: Refresh CPU Audit & Print Summary of Completed Controls ===
import json
import pathlib
import shutil
import subprocess
import sys

os.chdir(str(REPO_DIR))
subprocess.run([sys.executable, "scripts/cpu_review_audit.py", "--out-dir", "outputs"], check=False)

if DRIVE_READY and DRIVE_OUT_DIR is not None:
    for fname in ("cpu_review_audit.json", "stats_summary.json"):
        p = REPO_DIR / "outputs" / fname
        if p.is_file():
            shutil.copy2(p, DRIVE_OUT_DIR / fname)

print("=" * 78)
print("COMPLETED REVIEW CONTROL SUMMARIES")
print("=" * 78)
for summary_p in sorted((REPO_DIR / "outputs").glob("*/ext_review_*.json")):
    data = json.loads(summary_p.read_text(encoding="utf-8"))
    print(f"\\n>>> {data.get('model')} :: {data.get('control')} ({summary_p.name})")
    compact = {k: v for k, v in data.items() if k not in ("version", "per_seed", "timestamp_utc")}
    print(json.dumps(compact, indent=2)[:1200])
"""
        ),
    ]

    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.11.0",
            },
            "colab": {
                "provenance": [],
                "gpuType": "A100",
                "machine_shape": "hm",
            },
            "accelerator": "GPU",
        },
        "cells": cells,
    }


def build_s3_s5_notebook() -> dict:
    """Generates an L4-optimized Colab Pro notebook for Stage 3 (surgery_retention)
    and Stage 5 (official_sampling, seed-by-seed with 10-min periodic Drive backups)."""
    base = build_review_controls_notebook()
    base["metadata"]["colab"]["gpuType"] = "L4"
    base["metadata"]["colab"]["machine_shape"] = "hm"

    base["cells"][1]["source"] = [
        ln.replace('STAGES = "1,2,4"', 'STAGES = "3,5"')
        for ln in base["cells"][1]["source"]
    ]

    base["cells"][0] = _md_cell(
        """
# C-BARR External-Review Controls — Stage 3 & Stage 5 L4 Runner (`v0.9.25`)

Runs the remaining L4-compatible external-review controls with **seed-by-seed & periodic 10-minute Google Drive checkpointing**:
1. **Stage 3 (`surgery_retention`)** — `Qwen/Qwen3.5-4B` (1,000 hard-math items: 50 GSM8K-Hard + 50 MATH-500 L4-L5 × 2 modes × 5 alphas)
2. **Stage 3 (`surgery_retention`)** — `nvidia/NVIDIA-Nemotron-Nano-9B-v2` (1,000 hard-math items)
3. **Stage 5 (`official_sampling`, 3 seeds)** — `Qwen/Qwen3.5-4B` (`T=1.0, top_p=0.95, top_k=20, pp=1.5`, backed up after each seed `42`, `43`, `44`)
4. **Stage 5 (`official_sampling`, 3 seeds)** — `Qwen/Qwen3-4B` (`T=0.6, top_p=0.95, top_k=20, pp=0.0`, backed up after each seed `42`, `43`, `44`)

> **Runtime:** *Runtime → Change runtime type →* **L4 GPU + High-RAM**, then *Runtime → Run all*.
"""
    )

    base["cells"][5] = _code_cell(
        """
# === Cell 5: Execute Stage 3 (Surgery Retention) & Stage 5 (Official Sampling) with Periodic Drive Sync ===
import datetime as dt
import os
import pathlib
import shutil
import subprocess
import sys
import threading
import time

os.chdir(str(REPO_DIR))

RUN_ID = f"colab_s3s5_{dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
LOG_DIR = REPO_DIR / "outputs" / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)
TIMINGS_FILE = LOG_DIR / f"review_controls_{RUN_ID}_timings.tsv"
TIMINGS_FILE.write_text("", encoding="utf-8")

# Ordered priority plan: finish both hybrid models' Stage 3 first, then 3-seed Stage 5 seed-by-seed
JOB_PLAN = [
    ("Qwen/Qwen3.5-4B", "3", "surgery_retention", "42"),
    ("nvidia/NVIDIA-Nemotron-Nano-9B-v2", "3", "surgery_retention", "42"),
    ("Qwen/Qwen3.5-4B", "5", "official_sampling", "42"),
    ("Qwen/Qwen3.5-4B", "5", "official_sampling", "42,43"),
    ("Qwen/Qwen3.5-4B", "5", "official_sampling", "42,43,44"),
    ("Qwen/Qwen3-4B", "5", "official_sampling", "42"),
    ("Qwen/Qwen3-4B", "5", "official_sampling", "42,43"),
    ("Qwen/Qwen3-4B", "5", "official_sampling", "42,43,44"),
]

def _slug(m: str) -> str:
    return m.replace("/", "__")

def _backup_model_to_drive(model_id: str, stage_log: pathlib.Path | None = None, quiet: bool = False) -> None:
    import tarfile
    # Always refresh compact local bundle in /content so results are downloadable even if Drive mount fails
    bundle_path = WORKSPACE_ROOT / "cbarr_review_controls_bundle.tar.gz"
    tmp_bundle = WORKSPACE_ROOT / ".cbarr_review_controls_bundle.tar.gz.tmp"
    try:
        with tarfile.open(tmp_bundle, "w:gz") as tf:
            for p in sorted((REPO_DIR / "outputs").glob("*/ext_review_*.json*")):
                if p.is_file() and not p.name.endswith(".gz"):
                    tf.add(p, arcname=str(p.relative_to(REPO_DIR)))
        tmp_bundle.replace(bundle_path)
    except Exception:
        pass
    if not DRIVE_READY or DRIVE_OUT_DIR is None:
        if not quiet:
            print(f"[Local Backup] Updated {bundle_path} ({bundle_path.stat().st_size / 1024:.1f} KB)", flush=True)
        return
    slug = _slug(model_id)
    src_dir = REPO_DIR / "outputs" / slug
    dst_dir = DRIVE_OUT_DIR / slug
    dst_dir.mkdir(parents=True, exist_ok=True)
    n_copied = 0
    for f in src_dir.glob("ext_review_*"):
        if f.is_file():
            try:
                shutil.copy2(f, dst_dir / f.name)
                n_copied += 1
            except Exception:
                pass
    if stage_log is not None and stage_log.is_file() and DRIVE_LOG_DIR is not None:
        try:
            shutil.copy2(stage_log, DRIVE_LOG_DIR / stage_log.name)
        except Exception:
            pass
    for top_f in ("EXPERIMENT_LOG.md", "outputs/experiment_history.jsonl"):
        p = REPO_DIR / top_f
        if p.is_file():
            try:
                shutil.copy2(p, pathlib.Path(DRIVE_BACKUP_DIR) / p.name)
            except Exception:
                pass
    if not quiet:
        print(f"[Drive Backup] Synced {n_copied} file(s) for {model_id} -> {dst_dir}", flush=True)

def _prune_hf_model_cache() -> None:
    hub_dir = HF_CACHE_DIR / "hub"
    if hub_dir.is_dir():
        for p in hub_dir.glob("models--*"):
            shutil.rmtree(p, ignore_errors=True)
    free_gb = shutil.disk_usage(str(HF_CACHE_DIR)).free / (1024 ** 3)
    print(f"[Disk] Pruned HF model weights cache | Free local disk: {free_gb:.1f} GiB", flush=True)

for j_idx, (model_id, st, ctrl, seeds_arg) in enumerate(JOB_PLAN, 1):
    slug = _slug(model_id)
    seed_tag = seeds_arg.replace(",", "_")
    stage_log = LOG_DIR / f"review_controls_{RUN_ID}_s{st}_{ctrl}_{slug}_s{seed_tag}.log"
    cmd = [
        sys.executable, "scripts/ext_review_controls.py",
        "--control", ctrl,
        "--model", model_id,
        "--out-dir", "outputs",
        "--dtype", "auto",
        "--shards", "auto",
        "--seeds", seeds_arg,
        "--batch-size", "auto",
        "--alpha-batch-size", "auto",
    ]
    print("=" * 78, flush=True)
    print(f">>> [{j_idx}/{len(JOB_PLAN)}] Stage {st} ({ctrl}) | {model_id} | seeds={seeds_arg}", flush=True)
    print("=" * 78, flush=True)

    stop_sync = threading.Event()
    def _periodic_sync(mid: str = model_id, slog: pathlib.Path = stage_log, ev: threading.Event = stop_sync) -> None:
        while not ev.wait(600.0):
            _backup_model_to_drive(mid, slog, quiet=True)
            print(f"[Drive AutoSync] Periodic checkpoint flushed for {mid} ({time.strftime('%H:%M:%SZ', time.gmtime())})", flush=True)

    sync_thread = threading.Thread(target=_periodic_sync, daemon=True)
    sync_thread.start()

    t0 = time.perf_counter()
    try:
        with stage_log.open("w", encoding="utf-8") as lf:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=os.environ.copy())
            assert proc.stdout is not None
            for line in proc.stdout:
                print(line, end="")
                lf.write(line)
            rc = proc.wait()
    finally:
        stop_sync.set()
        sync_thread.join(timeout=5.0)

    dur = int(time.perf_counter() - t0)
    status = "PASS" if rc == 0 else "FAIL"
    with TIMINGS_FILE.open("a", encoding="utf-8") as tf:
        tf.write(f"Stage{st}_{ctrl}_{slug}_s{seed_tag}\\t{status}\\t{dur}\\n")

    subprocess.run([
        sys.executable, "scripts/log_experiment.py",
        "--run-id", RUN_ID,
        "--status", "RUNNING" if rc == 0 else "FAILED",
        "--command", f"colab_s3s5 job={j_idx}/{len(JOB_PLAN)} ctrl={ctrl} seeds={seeds_arg}",
        "--out-dir", "outputs",
        "--timings-file", str(TIMINGS_FILE),
        "--log-file", str(stage_log),
        "--loop-name", f"Colab-S{st}:{ctrl}:{slug}:s{seed_tag}",
        "--notes", f"{status} {ctrl} ({seeds_arg}) on {model_id} in {dur}s",
        "--upsert",
    ], check=False)

    _backup_model_to_drive(model_id, stage_log)

    # Always print full compact JSON summary so results survive even if Drive is unmounted and VM recycles
    import json as _json
    for _sp in sorted((REPO_DIR / "outputs" / slug).glob(f"ext_review_*{ctrl.split('_')[0]}*.json")):
        if _sp.is_file():
            try:
                _payload = _json.loads(_sp.read_text(encoding="utf-8"))
                print(f"[SUMMARY_JSON:{_sp.name}] " + _json.dumps(_payload, separators=(",", ":")), flush=True)
            except Exception:
                pass

    if rc != 0:
        raise RuntimeError(f"Job {j_idx} Stage {st} ({ctrl}) failed on {model_id} (rc={rc}). See {stage_log}")

    next_model = JOB_PLAN[j_idx][0] if j_idx < len(JOB_PLAN) else ""
    if AUTO_PRUNE_HF_AFTER_MODEL and next_model != model_id:
        _prune_hf_model_cache()

subprocess.run([
    sys.executable, "scripts/log_experiment.py",
    "--run-id", RUN_ID,
    "--status", "PASSED",
    "--command", "colab_s3s5 complete",
    "--out-dir", "outputs",
    "--timings-file", str(TIMINGS_FILE),
    "--loop-name", "Colab-S3S5-Complete",
    "--notes", f"Completed all {len(JOB_PLAN)} Stage 3 & Stage 5 jobs",
    "--upsert",
], check=False)
print(">>> ALL STAGE 3 & STAGE 5 REVIEW CONTROL JOBS COMPLETE!")
"""
    )
    return base


def main() -> None:
    nb = build_review_controls_notebook()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(nb, indent=2) + "\n", encoding="utf-8")
    print(f"[ok] Wrote & AST-verified {OUT_PATH} ({len(nb['cells'])} cells)")

    s3s5_path = REPO_ROOT / "notebooks" / "C_BARR_Review_Controls_S3_S5_Colab.ipynb"
    s3s5_nb = build_s3_s5_notebook()
    s3s5_path.write_text(json.dumps(s3s5_nb, indent=2) + "\n", encoding="utf-8")
    print(f"[ok] Wrote & AST-verified {s3s5_path} ({len(s3s5_nb['cells'])} cells)")

    q4_path = REPO_ROOT / "notebooks" / "C_BARR_Review_Controls_Qwen4_Colab.ipynb"
    q4_nb = build_review_controls_notebook()
    q4_nb["metadata"]["colab"]["gpuType"] = "G4"
    q4_nb["metadata"]["colab"]["machine_shape"] = "hm"
    q4_nb["cells"][1]["source"] = [
        ln.replace('STAGES = "remaining"', 'STAGES = "1,4,2,3"').replace(
            'MODELS_OVERRIDE = ""', 'MODELS_OVERRIDE = "Qwen/Qwen4-35B-A3B-FP8"'
        )
        for ln in q4_nb["cells"][1]["source"]
    ]
    q4_path.write_text(json.dumps(q4_nb, indent=2) + "\n", encoding="utf-8")
    print(f"[ok] Wrote & AST-verified {q4_path} ({len(q4_nb['cells'])} cells)")


if __name__ == "__main__":
    main()
