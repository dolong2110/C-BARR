#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# C-BARR Qwen 4 End-to-End GPU Evaluation Runner
# ==============================================================================
# Runs the full C-BARR benchmark, hybrid Gated DeltaNet + QSA + PLE state
# surgery, M2-ZeroTok / M2-Adapt+State, external baselines, OOD IFBench,
# MATH-500, and Prefill MLP probe on Alibaba's Qwen 4 MoE family:
#   - Qwen/Qwen4-35B-A3B-FP8  (default: ~62 GiB VRAM, or ~41 GiB with --offload-ple-cpu)
#   - Qwen/Qwen4-35B-A3B      (--bf16:  ~116 GiB VRAM, or ~75 GiB with --offload-ple-cpu)
#
# Examples:
#   bash scripts/run_gpu_qwen4.sh                                    # Auto vLLM (20x+ faster) w/ HF fallback
#   bash scripts/run_gpu_qwen4.sh --backend vllm --mtp --push        # Force vLLM + Qwen4 MTP spec-decode
#   bash scripts/run_gpu_qwen4.sh --install-vllm --push              # Auto-install vLLM if missing, then run
#   bash scripts/run_gpu_qwen4.sh --backend hf --offload-ple-cpu     # Pure HF PyTorch fallback
#   bash scripts/run_gpu_qwen4.sh --bf16 --gpu 0,1,2,3               # Full BF16 (TP=4 on 4xL40)
#   bash scripts/run_gpu_qwen4.sh --reasoning-effort low             # Test Qwen4 low effort tier
#   bash scripts/run_gpu_qwen4.sh --mock --out-dir /tmp/cbarr_q4     # Offline CPU smoke test
# ==============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

PYTHON_BIN="${PYTHON_BIN:-}"
if [ -z "$PYTHON_BIN" ]; then
  if [ -x "$REPO_ROOT/.venv/bin/python" ]; then
    PYTHON_BIN="$REPO_ROOT/.venv/bin/python"
  elif command -v python3 >/dev/null 2>&1; then
    PYTHON_BIN="$(command -v python3)"
  else
    PYTHON_BIN="python"
  fi
fi

MODEL_ID="Qwen/Qwen4-35B-A3B-FP8"
OUT_DIR="outputs"
DATA_DIR="data"
FIG_DIR="paper/figures"
TABLE_DIR="paper/tables"
SHARDS="auto"
WORKERS_PER_GPU="auto"
GPU_IDS=""
STAGES="all"
IS_MOCK=0
OFFLINE=0
OFFLOAD_PLE_CPU=0
DEVICE_MAP=""
REASONING_EFFORT=""
WITH_SAMPLING=0
SAMPLE_SEEDS="42 43 44"
LATENCY_LIMIT=50
DO_COMMIT=0
DO_PUSH=0
FORCE_STATE_SURGERY=0
HF_HOME_ARG=""
BACKEND="auto"
VLLM_URLS_ARG=""
VLLM_CONCURRENCY=0
TP_ARG="auto"
ENABLE_MTP=0
INSTALL_VLLM=0
VLLM_PORT_BASE=8100

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model) MODEL_ID="$2"; shift 2 ;;
    --fp8) MODEL_ID="Qwen/Qwen4-35B-A3B-FP8"; shift ;;
    --bf16) MODEL_ID="Qwen/Qwen4-35B-A3B"; shift ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --data-dir) DATA_DIR="$2"; shift 2 ;;
    --shards) SHARDS="$2"; shift 2 ;;
    --workers-per-gpu) WORKERS_PER_GPU="$2"; shift 2 ;;
    --gpu-boost)
      WORKERS_PER_GPU="max"
      export CBARR_GPU_BOOST=1
      export CBARR_WORKERS_PER_GPU="max"
      shift
      ;;
    --gpu|--gpu-ids) GPU_IDS="$2"; shift 2 ;;
    --stages) STAGES="$2"; shift 2 ;;
    --offload-ple-cpu) OFFLOAD_PLE_CPU=1; shift ;;
    --device-map) DEVICE_MAP="$2"; shift 2 ;;
    --reasoning-effort) REASONING_EFFORT="$2"; shift 2 ;;
    --with-sampling) WITH_SAMPLING=1; shift ;;
    --sample-seeds) SAMPLE_SEEDS="$2"; shift 2 ;;
    --latency-limit) LATENCY_LIMIT="$2"; shift 2 ;;
    --hf-home) HF_HOME_ARG="$2"; shift 2 ;;
    --offline) OFFLINE=1; shift ;;
    --mock) IS_MOCK=1; shift ;;
    --commit) DO_COMMIT=1; shift ;;
    --push) DO_COMMIT=1; DO_PUSH=1; shift ;;
    --no-push) DO_PUSH=0; shift ;;
    --force-state-surgery) FORCE_STATE_SURGERY=1; shift ;;
    --backend) BACKEND="$2"; shift 2 ;;
    --vllm-urls) VLLM_URLS_ARG="$2"; BACKEND="vllm"; shift 2 ;;
    --concurrency|--vllm-concurrency) VLLM_CONCURRENCY="$2"; shift 2 ;;
    --tp|--tensor-parallel-size) TP_ARG="$2"; shift 2 ;;
    --mtp|--enable-mtp) ENABLE_MTP=1; shift ;;
    --install-vllm) INSTALL_VLLM=1; shift ;;
    --vllm-port-base) VLLM_PORT_BASE="$2"; shift 2 ;;
    -h|--help)
      sed -n '3,22p' "$0"
      exit 0
      ;;
    *) echo "Unknown flag: $1" >&2; exit 2 ;;
  esac
done

export CBARR_COLOR="${CBARR_COLOR:-1}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM=false
if [ -z "$HF_HOME_ARG" ] && [ -z "${HF_HOME:-}" ] && [ -d "$HOME/maplecg_nfs" ] && [ -w "$HOME/maplecg_nfs" ]; then
  HF_HOME_ARG="$HOME/maplecg_nfs/.cbarr_hf_cache"
  mkdir -p "$HF_HOME_ARG"
fi
if [ -n "$HF_HOME_ARG" ]; then
  export HF_HOME="$HF_HOME_ARG"
fi
if [ "$OFFLINE" = "1" ]; then
  export HF_HUB_OFFLINE=1
  export TRANSFORMERS_OFFLINE=1
fi
if [ "$OFFLOAD_PLE_CPU" = "1" ]; then
  export CBARR_OFFLOAD_PLE_CPU=1
fi
if [ -n "$DEVICE_MAP" ]; then
  export CBARR_DEVICE_MAP="$DEVICE_MAP"
fi

ensure_numpy_abi_compat() {
  if "$PYTHON_BIN" -c "import numpy, matplotlib.transforms, scipy, sklearn
try:
    import ml_dtypes, xgrammar
except ImportError:
    pass" >/dev/null 2>&1; then
    return 0
  fi
  if [ "$OFFLINE" = "1" ]; then
    echo "[ERROR] NumPy ABI mismatch detected in --offline mode." >&2
    echo "        Fix with: $PYTHON_BIN -m pip install -U \"numpy>=2.0,<2.4\" \"matplotlib>=3.9\" \"scipy>=1.13\" \"scikit-learn>=1.5\"" >&2
    return 1
  fi
  echo "[Qwen4] Auto-healing NumPy 2.x ABI: pinning numpy>=2.0,<2.4 with matplotlib>=3.9, scipy>=1.13, scikit-learn>=1.5..."
  "$PYTHON_BIN" -m pip install -q --upgrade "numpy>=2.0,<2.4" "matplotlib>=3.9" "scipy>=1.13" "scikit-learn>=1.5"
  "$PYTHON_BIN" -c "import numpy, matplotlib.transforms, scipy, sklearn"
}

if [ "$IS_MOCK" = "0" ]; then
  ensure_numpy_abi_compat || true
  _has_qwen4_arch() {
    "$PYTHON_BIN" -c 'from transformers.models.auto.configuration_auto import CONFIG_MAPPING; assert "qwen4_moe" in CONFIG_MAPPING' >/dev/null 2>&1
  }
  if ! _has_qwen4_arch; then
    if [ "$OFFLINE" = "1" ]; then
      echo "[ERROR] Installed transformers does not recognize qwen4_moe (needed for $MODEL_ID; missing in --offline mode)." >&2
      echo "        Upgrade with: $PYTHON_BIN -m pip install --upgrade \"transformers>=5.26.0\"" >&2
      exit 1
    fi
    echo "[Qwen4] Upgrading transformers to >=5.26.0 (required for qwen4_moe architecture)..."
    "$PYTHON_BIN" -m pip install -q --upgrade "transformers>=5.26.0" accelerate || true
    if ! _has_qwen4_arch; then
      echo "[Qwen4] PyPI wheel did not provide qwen4_moe; installing transformers from GitHub main..."
      "$PYTHON_BIN" -m pip install -q --upgrade "git+https://github.com/huggingface/transformers.git"
    fi
    if ! _has_qwen4_arch; then
      echo "[ERROR] Installed transformers still does not recognize qwen4_moe (needed for $MODEL_ID)." >&2
      echo "        Upgrade with: $PYTHON_BIN -m pip install --upgrade \"transformers>=5.26.0\"" >&2
      exit 1
    fi
  fi
  if ! "$PYTHON_BIN" -c "import tiktoken, xgrammar" >/dev/null 2>&1; then
    if [ "$OFFLINE" = "1" ]; then
      echo "[ERROR] Qwen4 tokenizer requires tiktoken and xgrammar (missing in --offline mode)." >&2
      echo "        Install with: $PYTHON_BIN -m pip install tiktoken xgrammar" >&2
      exit 1
    fi
    echo "[Qwen4] Installing required Qwen4 tokenizer dependencies (tiktoken, xgrammar)..."
    "$PYTHON_BIN" -m pip install -q tiktoken xgrammar
  fi
  if [ "$OFFLINE" = "0" ]; then
    echo "[Qwen4] Pre-caching required Hugging Face Hub runtime kernels for $MODEL_ID..."
    "$PYTHON_BIN" -c 'import sys; from scripts.gpu_pool import prewarm_hf_hub_kernels; ok = prewarm_hf_hub_kernels(sys.argv[1]); print(f"[Qwen4] Hub kernel prewarm status: {ok}")' "$MODEL_ID"
  fi
fi

should_run() {
  local want="$1"
  if [ "$STAGES" = "all" ]; then
    [ "$want" = "sampling" ] && [ "$WITH_SAMPLING" = "0" ] && return 1
    return 0
  fi
  [[ ",$STAGES," == *",$want,"* ]]
}

banner() {
  echo ""
  echo "=============================================================================="
  echo ">>> [Qwen4] $1"
  echo "=============================================================================="
}

MODEL_SLUG="${MODEL_ID//\//__}"
mkdir -p "$OUT_DIR"

COMMON_GPU_FLAGS=(--out-dir "$OUT_DIR" --shards "$SHARDS")
if [ -n "$GPU_IDS" ]; then
  COMMON_GPU_FLAGS+=(--gpu-ids "$GPU_IDS")
fi
if [ "$IS_MOCK" = "1" ]; then
  COMMON_GPU_FLAGS+=(--mock)
fi

EXTRA_MATRIX_FLAGS=()
if [ "$OFFLOAD_PLE_CPU" = "1" ]; then
  EXTRA_MATRIX_FLAGS+=(--offload-ple-cpu)
fi
if [ -n "$DEVICE_MAP" ]; then
  EXTRA_MATRIX_FLAGS+=(--device-map "$DEVICE_MAP")
fi
if [ -n "$REASONING_EFFORT" ]; then
  EXTRA_MATRIX_FLAGS+=(--reasoning-effort "$REASONING_EFFORT")
fi

checkpoint_sync() {
  local tag="$1"
  local scope="${2:-model}"
  if [ "$IS_MOCK" = "1" ] || [ "$DO_COMMIT" = "0" ]; then
    return 0
  fi
  local sync_flags=(
    --mode push
    --repo-dir .
    --out-dir "$OUT_DIR"
    --label "qwen4-${tag}"
    --no-phase7
  )
  if [ "$scope" = "model" ]; then
    sync_flags+=(--models "$MODEL_ID")
  fi
  if [ "$DO_PUSH" = "1" ]; then
    sync_flags+=(--git-push)
  else
    sync_flags+=(--no-git-push)
  fi
  "$PYTHON_BIN" scripts/sync_results.py "${sync_flags[@]}" \
    || echo "[WARN] sync_results skipped/failed for $tag (continuing)"
}

# ------------------------------------------------------------------------------
# Hybrid High-Throughput Inference Backend Resolution (vLLM / SGLang + HF fallback)
#   Phase A (vLLM/SGLang): matrix, m2ext (m2_b512), external, ifbench, math500, sampling
#   Phase B (Native HF):   blend, m2ext (DynamicCache state surgery + latency), mlp, analyze
# ------------------------------------------------------------------------------
ACTIVE_BACKEND="hf"
EXTERNAL_POOL=0
VLLM_POOL_ACTIVE=0
POOL_STATE_FILE="/tmp/cbarr_vllm_pool_${MODEL_SLUG}_$$.env"

_stop_vllm_pool_if_owned() {
  if [ "$VLLM_POOL_ACTIVE" = "1" ] && [ "$EXTERNAL_POOL" = "0" ]; then
    bash "$SCRIPT_DIR/vllm_server_pool.sh" stop --state-file "$POOL_STATE_FILE" || true
    VLLM_POOL_ACTIVE=0
    unset CBARR_VLLM_URLS CBARR_VLLM_PIDS CBARR_VLLM_CONCURRENCY || true
    sleep 3
  fi
}
trap _stop_vllm_pool_if_owned EXIT

if [ "$IS_MOCK" = "0" ]; then
  if [ -n "$VLLM_URLS_ARG" ]; then
    ACTIVE_BACKEND="vllm"
    EXTERNAL_POOL=1
    VLLM_POOL_ACTIVE=1
    export CBARR_VLLM_URLS="$VLLM_URLS_ARG"
    [ "$VLLM_CONCURRENCY" -gt 0 ] && export CBARR_VLLM_CONCURRENCY="$VLLM_CONCURRENCY"
    echo "[Qwen4] Using caller-provided vLLM/SGLang pool: $CBARR_VLLM_URLS"
  elif [ "$BACKEND" = "hf" ]; then
    ACTIVE_BACKEND="hf"
    unset CBARR_VLLM_URLS CBARR_VLLM_CONCURRENCY || true
  else
    case "$BACKEND" in
      auto|vllm|sglang) ;;
      *) echo "[ERROR] Unknown --backend '$BACKEND' (expected auto|vllm|sglang|hf)" >&2; exit 2 ;;
    esac
    if [ "$BACKEND" = "sglang" ]; then
      if "$PYTHON_BIN" -c "import sglang" >/dev/null 2>&1; then
        ACTIVE_BACKEND="sglang"
      else
        echo "[ERROR] --backend sglang requested, but sglang is not installed." >&2
        exit 1
      fi
    else
      if ! "$PYTHON_BIN" -c "import vllm" >/dev/null 2>&1; then
        if [ "$INSTALL_VLLM" = "1" ] && [ "$OFFLINE" = "0" ]; then
          echo "[Qwen4] Installing vLLM for 20x-40x accelerated inference..."
          "$PYTHON_BIN" -m pip install -U vllm || echo "[WARN] pip install vllm failed; will check fallback."
          ensure_numpy_abi_compat || true
        fi
      fi
      if "$PYTHON_BIN" -c "import vllm" >/dev/null 2>&1; then
        ACTIVE_BACKEND="vllm"
      elif [ "$BACKEND" = "vllm" ]; then
        echo "[ERROR] --backend vllm requested, but vllm is not installed." >&2
        echo "        Install with: $PYTHON_BIN -m pip install -U vllm  (or pass --install-vllm)" >&2
        exit 1
      elif "$PYTHON_BIN" -c "import sglang" >/dev/null 2>&1; then
        ACTIVE_BACKEND="sglang"
      else
        ACTIVE_BACKEND="hf"
        echo "[Qwen4] vLLM/SGLang not installed; falling back to native HF PyTorch backend."
        echo "        Tip: run '$PYTHON_BIN -m pip install -U vllm' (or pass --install-vllm) for ~20x faster Qwen 4 runs."
      fi
    fi
  fi
fi

# Only spin up the vLLM/SGLang pool if at least one selected Phase A stage has uncached work
NEEDS_PHASE_A=0
if should_run "matrix" && [ ! -f "$OUT_DIR/$MODEL_SLUG/matrix_summary_diag491.json" ]; then
  NEEDS_PHASE_A=1
fi
if should_run "m2ext"; then
  M2_CACHE_FILE="$OUT_DIR/$MODEL_SLUG/ext_m2_state_adaptive_cache.jsonl"
  if [ ! -f "$M2_CACHE_FILE" ] || [ "$(wc -l < "$M2_CACHE_FILE" | tr -d ' ')" -lt 450 ]; then
    NEEDS_PHASE_A=1
  fi
fi
if should_run "external" && [ ! -f "$OUT_DIR/$MODEL_SLUG/ext_external_baselines.json" ]; then
  NEEDS_PHASE_A=1
fi
if should_run "ifbench" && [ ! -f "$OUT_DIR/$MODEL_SLUG/ext_ifbench_ood.json" ]; then
  NEEDS_PHASE_A=1
fi
if should_run "math500" && [ ! -f "$OUT_DIR/$MODEL_SLUG/ext_math500_eval.json" ]; then
  NEEDS_PHASE_A=1
fi
if should_run "sampling"; then
  for _s_chk in $SAMPLE_SEEDS; do
    _s_dir="$OUT_DIR/${MODEL_SLUG}__T1_tp0.95_pp0_s${_s_chk}"
    if [ ! -f "$_s_dir/matrix_summary_strict341.json" ] || [ ! -f "$_s_dir/ext_m2_state_adaptive.json" ]; then
      NEEDS_PHASE_A=1
      break
    fi
  done
fi

if [ "$IS_MOCK" = "0" ] && [ "$EXTERNAL_POOL" = "0" ] && [ "$NEEDS_PHASE_A" = "1" ] && { [ "$ACTIVE_BACKEND" = "vllm" ] || [ "$ACTIVE_BACKEND" = "sglang" ]; }; then
  banner "Phase A Setup: Launching Multi-Replica $ACTIVE_BACKEND Server Pool ($MODEL_ID, tp=$TP_ARG, mtp=$ENABLE_MTP)"
  POOL_ARGS=(
    start
    --model "$MODEL_ID"
    --engine "$ACTIVE_BACKEND"
    --tp "$TP_ARG"
    --port-base "$VLLM_PORT_BASE"
    --state-file "$POOL_STATE_FILE"
    --log-dir "$OUT_DIR/logs/vllm_pool_${MODEL_SLUG}"
  )
  [ -n "$GPU_IDS" ] && POOL_ARGS+=(--gpus "$GPU_IDS")
  [ "$ENABLE_MTP" = "1" ] && POOL_ARGS+=(--mtp)
  if bash "$SCRIPT_DIR/vllm_server_pool.sh" "${POOL_ARGS[@]}"; then
    # shellcheck disable=SC1090
    source "$POOL_STATE_FILE"
    VLLM_POOL_ACTIVE=1
    [ "$VLLM_CONCURRENCY" -gt 0 ] && export CBARR_VLLM_CONCURRENCY="$VLLM_CONCURRENCY"
    echo "[Qwen4] Active $ACTIVE_BACKEND pool: $CBARR_VLLM_URLS"
  elif [ "$ENABLE_MTP" = "1" ] && [ "$ACTIVE_BACKEND" = "vllm" ]; then
    echo "[WARN] vLLM failed with --mtp enabled; retrying cleanly without --mtp..." >&2
    POOL_ARGS_NOMTP=(
      start
      --model "$MODEL_ID"
      --engine "$ACTIVE_BACKEND"
      --tp "$TP_ARG"
      --port-base "$VLLM_PORT_BASE"
      --state-file "$POOL_STATE_FILE"
      --log-dir "$OUT_DIR/logs/vllm_pool_${MODEL_SLUG}"
    )
    [ -n "$GPU_IDS" ] && POOL_ARGS_NOMTP+=(--gpus "$GPU_IDS")
    if bash "$SCRIPT_DIR/vllm_server_pool.sh" "${POOL_ARGS_NOMTP[@]}"; then
      # shellcheck disable=SC1090
      source "$POOL_STATE_FILE"
      VLLM_POOL_ACTIVE=1
      [ "$VLLM_CONCURRENCY" -gt 0 ] && export CBARR_VLLM_CONCURRENCY="$VLLM_CONCURRENCY"
      echo "[Qwen4] Active $ACTIVE_BACKEND pool (no-MTP): $CBARR_VLLM_URLS"
    elif [ "$BACKEND" = "auto" ]; then
      echo "[WARN] $ACTIVE_BACKEND pool failed to start for $MODEL_ID (native Qwen4 requires vllm>=0.36.0 / nightly)." >&2
      echo "[WARN] Gracefully falling back to native Hugging Face PyTorch backend!" >&2
      ACTIVE_BACKEND="hf"
      VLLM_POOL_ACTIVE=0
      unset CBARR_VLLM_URLS CBARR_VLLM_PIDS CBARR_VLLM_CONCURRENCY || true
    else
      echo "[ERROR] Explicit --backend $ACTIVE_BACKEND failed to start for $MODEL_ID." >&2
      exit 1
    fi
  else
    if [ "$BACKEND" = "auto" ]; then
      echo "[WARN] $ACTIVE_BACKEND pool failed to start for $MODEL_ID (native Qwen4 requires vllm>=0.36.0 / nightly)." >&2
      echo "[WARN] Gracefully falling back to native Hugging Face PyTorch backend!" >&2
      ACTIVE_BACKEND="hf"
      VLLM_POOL_ACTIVE=0
      unset CBARR_VLLM_URLS CBARR_VLLM_PIDS CBARR_VLLM_CONCURRENCY || true
    else
      echo "[ERROR] Explicit --backend $ACTIVE_BACKEND failed to start for $MODEL_ID." >&2
      exit 1
    fi
  fi
fi

VLLM_CLIENT_FLAGS=()
if [ "$VLLM_POOL_ACTIVE" = "1" ] && [ -n "${CBARR_VLLM_URLS:-}" ]; then
  VLLM_CLIENT_FLAGS+=(--vllm-urls "$CBARR_VLLM_URLS")
  [ "$VLLM_CONCURRENCY" -gt 0 ] && VLLM_CLIENT_FLAGS+=(--concurrency "$VLLM_CONCURRENCY")
fi

# ------------------------------------------------------------------------------
# Stage helper functions (supports hybrid Phase A [vLLM] -> teardown -> Phase B [HF])
# ------------------------------------------------------------------------------
run_stage_matrix() {
  banner "Stage 1: Core C-BARR Matrix ($MODEL_ID | backend=$ACTIVE_BACKEND | PLE_CPU=$OFFLOAD_PLE_CPU | effort=${REASONING_EFFORT:-default})"
  if [ "$IS_MOCK" = "1" ]; then
    "$PYTHON_BIN" scripts/run_matrix.py \
      --model "$MODEL_ID" \
      --mock \
      --out-dir "$OUT_DIR" \
      --data-dir "$DATA_DIR" \
      --strict-diag \
      ${EXTRA_MATRIX_FLAGS[@]+"${EXTRA_MATRIX_FLAGS[@]}"}
  else
    M_ARGS=(
      --part all
      --models "$MODEL_ID"
      --shards "$SHARDS"
      --workers-per-gpu "$WORKERS_PER_GPU"
      --out-dir "$OUT_DIR"
      --data-dir "$DATA_DIR"
      --no-unpack
      --skip-smoke
      --skip-preflight
      --no-w7
      --no-r6
      --no-ifbench
      --no-analyze
      --no-push
    )
    [ "$WORKERS_PER_GPU" = "max" ] && M_ARGS+=(--gpu-boost)
    [ -n "$GPU_IDS" ] && M_ARGS+=(--gpu "$GPU_IDS")
    [ -n "$HF_HOME_ARG" ] && M_ARGS+=(--hf-home "$HF_HOME_ARG")
    [ "$OFFLINE" = "1" ] && M_ARGS+=(--offline)
    bash scripts/run_gpu_phases_4_to_6.sh "${M_ARGS[@]}"
  fi
  checkpoint_sync "matrix-${MODEL_SLUG}"
}

run_stage_blend() {
  banner "Stage 2: Gated DeltaNet + QSA Indexer + PLE State Surgery ($MODEL_ID)"
  "$PYTHON_BIN" scripts/ext_deltanet_blend.py \
    --model "$MODEL_ID" \
    --alphas 0.0 0.25 0.5 0.75 1.0 \
    "${COMMON_GPU_FLAGS[@]}"
  "$PYTHON_BIN" scripts/ext_deltanet_blend.py \
    --model "$MODEL_ID" \
    --alphas 0.0 0.25 0.5 0.75 1.0 \
    --blend-conv-state \
    --evict-think-kv \
    --out-json "$OUT_DIR/$MODEL_SLUG/ext_deltanet_blend_conv_kv.json" \
    "${COMMON_GPU_FLAGS[@]}"
  checkpoint_sync "blend-${MODEL_SLUG}"
}

run_stage_m2ext_vllm_prepass() {
  banner "Stage 3a (vLLM Fast Pass): M2-Adapt B=512 Generation ($MODEL_ID)"
  "$PYTHON_BIN" scripts/ext_m2_state_and_adaptive.py \
    --model "$MODEL_ID" \
    --workers-per-gpu "$WORKERS_PER_GPU" \
    --skip-state-surgery \
    ${VLLM_CLIENT_FLAGS[@]+"${VLLM_CLIENT_FLAGS[@]}"} \
    "${COMMON_GPU_FLAGS[@]}"
}

run_stage_m2ext_hf() {
  banner "Stage 3: End-to-End M2-ZeroTok & M2-Adapt+State ($MODEL_ID | Native HF State Surgery)"
  M2EXT_EXTRA=()
  [ "$FORCE_STATE_SURGERY" = "1" ] && M2EXT_EXTRA+=(--force-state-surgery)
  "$PYTHON_BIN" scripts/ext_m2_state_and_adaptive.py \
    --model "$MODEL_ID" \
    --workers-per-gpu "$WORKERS_PER_GPU" \
    --upgrade-v07 \
    --benchmark-latency \
    --latency-limit "$LATENCY_LIMIT" \
    --vllm-urls none \
    ${M2EXT_EXTRA[@]+"${M2EXT_EXTRA[@]}"} \
    "${COMMON_GPU_FLAGS[@]}"
  checkpoint_sync "m2ext-${MODEL_SLUG}"
}

run_stage_external() {
  banner "Stage 4: External Baselines & PromptRep Composition ($MODEL_ID | backend=$ACTIVE_BACKEND)"
  "$PYTHON_BIN" scripts/ext_external_baselines.py \
    --model "$MODEL_ID" \
    --workers-per-gpu "$WORKERS_PER_GPU" \
    --with-composition \
    ${VLLM_CLIENT_FLAGS[@]+"${VLLM_CLIENT_FLAGS[@]}"} \
    "${COMMON_GPU_FLAGS[@]}"
  checkpoint_sync "external-${MODEL_SLUG}"
}

run_stage_ifbench() {
  banner "Stage 5: Zero-Shot OOD IFBench ($MODEL_ID | backend=$ACTIVE_BACKEND)"
  "$PYTHON_BIN" scripts/ext_ifbench_ood.py \
    --model "$MODEL_ID" \
    --workers-per-gpu "$WORKERS_PER_GPU" \
    ${VLLM_CLIENT_FLAGS[@]+"${VLLM_CLIENT_FLAGS[@]}"} \
    "${COMMON_GPU_FLAGS[@]}"
  checkpoint_sync "ifbench-${MODEL_SLUG}"
}

run_stage_math500() {
  banner "Stage 6: Competition MATH-500 ($MODEL_ID | backend=$ACTIVE_BACKEND)"
  "$PYTHON_BIN" scripts/ext_math500_eval.py \
    --model "$MODEL_ID" \
    --workers-per-gpu "$WORKERS_PER_GPU" \
    ${VLLM_CLIENT_FLAGS[@]+"${VLLM_CLIENT_FLAGS[@]}"} \
    "${COMMON_GPU_FLAGS[@]}"
  checkpoint_sync "math500-${MODEL_SLUG}"
}

run_stage_mlp() {
  banner "Stage 7: Zero-Generation Prefill MLP Probe ($MODEL_ID)"
  MLP_ARGS=(--model "$MODEL_ID" --out-dir "$OUT_DIR" --shards "$SHARDS" --workers-per-gpu "$WORKERS_PER_GPU")
  [ -n "$GPU_IDS" ] && MLP_ARGS+=(--gpu-ids "$GPU_IDS")
  [ "$IS_MOCK" = "1" ] && MLP_ARGS+=(--mock)
  [ -f "$OUT_DIR/llm_paraphrased_ifeval_450.jsonl" ] && MLP_ARGS+=(--llm-paraphrase --llm-paraphrase-cache "$OUT_DIR/llm_paraphrased_ifeval_450.jsonl")
  "$PYTHON_BIN" scripts/ext_prefill_mlp.py "${MLP_ARGS[@]}"
  checkpoint_sync "mlp-${MODEL_SLUG}"
}

run_stage_sampling() {
  banner "Stage 8: Official Qwen4 Thinking Sampling Validation (T=1.0, top_p=0.95, seeds=$SAMPLE_SEEDS | backend=$ACTIVE_BACKEND)"
  for SEED in $SAMPLE_SEEDS; do
    if [ "$IS_MOCK" = "1" ]; then
      "$PYTHON_BIN" scripts/run_matrix.py \
        --model "$MODEL_ID" \
        --mock \
        --out-dir "$OUT_DIR" \
        --data-dir "$DATA_DIR" \
        --strict-diag \
        --temperature 1.0 \
        --top-p 0.95 \
        --presence-penalty 0.0 \
        --seed "$SEED" \
        ${EXTRA_MATRIX_FLAGS[@]+"${EXTRA_MATRIX_FLAGS[@]}"}
    else
      S_ARGS=(
        --part all
        --models "$MODEL_ID"
        --shards "$SHARDS"
        --workers-per-gpu "$WORKERS_PER_GPU"
        --out-dir "$OUT_DIR"
        --data-dir "$DATA_DIR"
        --temperature 1.0
        --top-p 0.95
        --presence-penalty 0.0
        --seed "$SEED"
        --strict-only
        --no-unpack
        --skip-smoke
        --skip-preflight
        --no-w7
        --no-r6
        --no-ifbench
        --no-analyze
        --no-push
      )
      [ "$WORKERS_PER_GPU" = "max" ] && S_ARGS+=(--gpu-boost)
      [ -n "$GPU_IDS" ] && S_ARGS+=(--gpu "$GPU_IDS")
      [ -n "$HF_HOME_ARG" ] && S_ARGS+=(--hf-home "$HF_HOME_ARG")
      [ "$OFFLINE" = "1" ] && S_ARGS+=(--offline)
      bash scripts/run_gpu_phases_4_to_6.sh "${S_ARGS[@]}"
      # Also compute M2-Adapt on each sampled seed so Table 5 reports both M2 & M2-Adapt
      "$PYTHON_BIN" scripts/ext_m2_state_and_adaptive.py \
        --model "$MODEL_ID" \
        --model-slug "${MODEL_SLUG}__T1_tp0.95_pp0_s${SEED}" \
        --workers-per-gpu "$WORKERS_PER_GPU" \
        --skip-state-surgery \
        ${VLLM_CLIENT_FLAGS[@]+"${VLLM_CLIENT_FLAGS[@]}"} \
        "${COMMON_GPU_FLAGS[@]}"
    fi
  done
  checkpoint_sync "sampling-${MODEL_SLUG}" "all"
}

run_stage_analyze() {
  banner "Stage 9: Phase 7 Analysis & Anonymity Audit"
  ensure_numpy_abi_compat
  N_BOOT=10000
  if [ "$IS_MOCK" = "1" ]; then
    N_BOOT=200
    FIG_DIR="$OUT_DIR/figs"
    TABLE_DIR="$OUT_DIR/tables"
  fi
  "$PYTHON_BIN" scripts/analyze_and_plot.py \
    --out-dir "$OUT_DIR" \
    --fig-dir "$FIG_DIR" \
    --table-dir "$TABLE_DIR" \
    --n-boot "$N_BOOT"
  bash scripts/check_anonymity.sh
  if [ "$IS_MOCK" = "0" ] && [ "$DO_COMMIT" = "1" ]; then
    SYNC_PUSH=(--no-git-push)
    [ "$DO_PUSH" = "1" ] && SYNC_PUSH=(--git-push)
    "$PYTHON_BIN" scripts/sync_results.py \
      --mode push \
      --repo-dir . \
      --out-dir "$OUT_DIR" \
      --label "qwen4-phase7-${MODEL_SLUG}" \
      "${SYNC_PUSH[@]}" || echo "[WARN] Final sync_results skipped/failed"
  fi
}

if [ "$VLLM_POOL_ACTIVE" = "1" ]; then
  # Phase A: Run ALL generation-heavy stages concurrently against the warm vLLM/SGLang pool!
  if should_run "matrix"; then run_stage_matrix; fi
  if should_run "m2ext"; then run_stage_m2ext_vllm_prepass; fi
  if should_run "external"; then run_stage_external; fi
  if should_run "ifbench"; then run_stage_ifbench; fi
  if should_run "math500"; then run_stage_math500; fi
  if should_run "sampling"; then run_stage_sampling; fi

  # Release 100% of GPU VRAM before tensor-level HF state surgery & prefill MLP stages
  if [ "$EXTERNAL_POOL" = "0" ]; then
    banner "Phase A Complete -> Stopping $ACTIVE_BACKEND Pool for Native HF State Surgery (Phase B)"
    _stop_vllm_pool_if_owned
  else
    unset CBARR_VLLM_URLS CBARR_VLLM_CONCURRENCY || true
  fi
  ACTIVE_BACKEND="hf"
  VLLM_CLIENT_FLAGS=()

  # Phase B: Tensor-level PyTorch DynamicCache state surgery, hidden-state Prefill MLP, and Phase 7 analysis
  if should_run "blend"; then run_stage_blend; fi
  if should_run "m2ext"; then run_stage_m2ext_hf; fi
  if should_run "mlp"; then run_stage_mlp; fi
  if should_run "analyze"; then run_stage_analyze; fi
else
  # Pure Native HF / Mock sequential pipeline
  if should_run "matrix"; then run_stage_matrix; fi
  if should_run "blend"; then run_stage_blend; fi
  if should_run "m2ext"; then run_stage_m2ext_hf; fi
  if should_run "external"; then run_stage_external; fi
  if should_run "ifbench"; then run_stage_ifbench; fi
  if should_run "math500"; then run_stage_math500; fi
  if should_run "mlp"; then run_stage_mlp; fi
  if should_run "sampling"; then run_stage_sampling; fi
  if should_run "analyze"; then run_stage_analyze; fi
fi

banner "COMPLETED QWEN4 EVALUATION SUITE ($MODEL_ID)"
