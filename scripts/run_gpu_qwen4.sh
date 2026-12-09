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
#   bash scripts/run_gpu_qwen4.sh                                    # FP8 default on H100/2xL40
#   bash scripts/run_gpu_qwen4.sh --offload-ple-cpu --gpu 0,1,2,3    # FP8 1 worker per 48GB L40
#   bash scripts/run_gpu_qwen4.sh --bf16 --gpu 0,1                   # Full BF16 on 2x80GB H100/A100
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

if [ "$IS_MOCK" = "0" ]; then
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
  if [ "$IS_MOCK" = "1" ] || [ "$DO_COMMIT" = "0" ]; then
    return 0
  fi
  local push_flag=()
  if [ "$DO_PUSH" = "1" ]; then
    push_flag=(--push)
  fi
  "$PYTHON_BIN" scripts/sync_results.py \
    --mode pack \
    --out-dir "$OUT_DIR" \
    --models "$MODEL_ID" \
    --commit-msg "results(qwen4): ${tag}" \
    "${push_flag[@]}" || echo "[WARN] sync_results skipped/failed for $tag (continuing)"
}

# ------------------------------------------------------------------------------
# Stage 1: Core C-BARR Matrix (seed_60, dev_60, eval_450, diag_491)
# ------------------------------------------------------------------------------
if should_run "matrix"; then
  banner "Stage 1: Core C-BARR Matrix ($MODEL_ID | PLE_CPU=$OFFLOAD_PLE_CPU | effort=${REASONING_EFFORT:-default})"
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
      --no-push
    )
    [ "$WORKERS_PER_GPU" = "max" ] && M_ARGS+=(--gpu-boost)
    [ -n "$GPU_IDS" ] && M_ARGS+=(--gpu "$GPU_IDS")
    [ -n "$HF_HOME_ARG" ] && M_ARGS+=(--hf-home "$HF_HOME_ARG")
    [ "$OFFLINE" = "1" ] && M_ARGS+=(--offline)
    bash scripts/run_gpu_phases_4_to_6.sh "${M_ARGS[@]}"
  fi
  checkpoint_sync "matrix-${MODEL_SLUG}"
fi

# ------------------------------------------------------------------------------
# Stage 2: Hybrid Gated DeltaNet + QSA Indexer + PLE State Surgery on E_hurt
# ------------------------------------------------------------------------------
if should_run "blend"; then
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
fi

# ------------------------------------------------------------------------------
# Stage 3: End-to-End M2-ZeroTok, M2-Adapt, M2-Adapt+State & Live Latency
# ------------------------------------------------------------------------------
if should_run "m2ext"; then
  banner "Stage 3: End-to-End M2-ZeroTok & M2-Adapt+State ($MODEL_ID)"
  M2EXT_EXTRA=()
  [ "$FORCE_STATE_SURGERY" = "1" ] && M2EXT_EXTRA+=(--force-state-surgery)
  "$PYTHON_BIN" scripts/ext_m2_state_and_adaptive.py \
    --model "$MODEL_ID" \
    --workers-per-gpu "$WORKERS_PER_GPU" \
    --upgrade-v07 \
    --benchmark-latency \
    --latency-limit "$LATENCY_LIMIT" \
    ${M2EXT_EXTRA[@]+"${M2EXT_EXTRA[@]}"} \
    "${COMMON_GPU_FLAGS[@]}"
  checkpoint_sync "m2ext-${MODEL_SLUG}"
fi

# ------------------------------------------------------------------------------
# Stage 4: External Baselines (s1_250, PromptRep) & Composition
# ------------------------------------------------------------------------------
if should_run "external"; then
  banner "Stage 4: External Baselines & PromptRep Composition ($MODEL_ID)"
  "$PYTHON_BIN" scripts/ext_external_baselines.py \
    --model "$MODEL_ID" \
    --workers-per-gpu "$WORKERS_PER_GPU" \
    --with-composition \
    "${COMMON_GPU_FLAGS[@]}"
  checkpoint_sync "external-${MODEL_SLUG}"
fi

# ------------------------------------------------------------------------------
# Stage 5: Zero-Shot OOD IFBench (300 prompts)
# ------------------------------------------------------------------------------
if should_run "ifbench"; then
  banner "Stage 5: Zero-Shot OOD IFBench ($MODEL_ID)"
  "$PYTHON_BIN" scripts/ext_ifbench_ood.py \
    --model "$MODEL_ID" \
    --workers-per-gpu "$WORKERS_PER_GPU" \
    "${COMMON_GPU_FLAGS[@]}"
  checkpoint_sync "ifbench-${MODEL_SLUG}"
fi

# ------------------------------------------------------------------------------
# Stage 6: Competition MATH-500 (200 prompts)
# ------------------------------------------------------------------------------
if should_run "math500"; then
  banner "Stage 6: Competition MATH-500 ($MODEL_ID)"
  "$PYTHON_BIN" scripts/ext_math500_eval.py \
    --model "$MODEL_ID" \
    --workers-per-gpu "$WORKERS_PER_GPU" \
    "${COMMON_GPU_FLAGS[@]}"
  checkpoint_sync "math500-${MODEL_SLUG}"
fi

# ------------------------------------------------------------------------------
# Stage 7: Zero-Generation Prefill MLP Probe (Hyper-Connection Stream Pooled)
# ------------------------------------------------------------------------------
if should_run "mlp"; then
  banner "Stage 7: Zero-Generation Prefill MLP Probe ($MODEL_ID)"
  MLP_ARGS=(--model "$MODEL_ID" --out-dir "$OUT_DIR" --shards "$SHARDS" --workers-per-gpu "$WORKERS_PER_GPU")
  [ -n "$GPU_IDS" ] && MLP_ARGS+=(--gpu-ids "$GPU_IDS")
  [ "$IS_MOCK" = "1" ] && MLP_ARGS+=(--mock)
  [ -f "$OUT_DIR/llm_paraphrased_ifeval_450.jsonl" ] && MLP_ARGS+=(--llm-para-file "$OUT_DIR/llm_paraphrased_ifeval_450.jsonl")
  "$PYTHON_BIN" scripts/ext_prefill_mlp.py "${MLP_ARGS[@]}"
  checkpoint_sync "mlp-${MODEL_SLUG}"
fi

# ------------------------------------------------------------------------------
# Stage 8 (Optional --with-sampling): Official Qwen4 Thinking Sampling Preset
#   Qwen4 official thinking preset: temperature=1.0, top_p=0.95, presence_penalty=0.0
# ------------------------------------------------------------------------------
if should_run "sampling"; then
  banner "Stage 8: Official Qwen4 Thinking Sampling Validation (T=1.0, top_p=0.95, seeds=$SAMPLE_SEEDS)"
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
        --no-push
      )
      [ "$WORKERS_PER_GPU" = "max" ] && S_ARGS+=(--gpu-boost)
      [ -n "$GPU_IDS" ] && S_ARGS+=(--gpu "$GPU_IDS")
      [ -n "$HF_HOME_ARG" ] && S_ARGS+=(--hf-home "$HF_HOME_ARG")
      [ "$OFFLINE" = "1" ] && S_ARGS+=(--offline)
      bash scripts/run_gpu_phases_4_to_6.sh "${S_ARGS[@]}"
    fi
  done
  checkpoint_sync "sampling-${MODEL_SLUG}"
fi

# ------------------------------------------------------------------------------
# Stage 9: Phase 7 Analysis, Tables, Figures & Anonymity Audit
# ------------------------------------------------------------------------------
if should_run "analyze"; then
  banner "Stage 9: Phase 7 Analysis & Anonymity Audit"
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
    SYNC_PUSH=()
    [ "$DO_PUSH" = "1" ] && SYNC_PUSH=(--push)
    "$PYTHON_BIN" scripts/sync_results.py \
      --mode pack \
      --out-dir "$OUT_DIR" \
      --commit-msg "results(qwen4): unified Phase 7 tables/figures with ${MODEL_SLUG}" \
      "${SYNC_PUSH[@]}" || echo "[WARN] Final sync_results skipped/failed"
  fi
fi

banner "COMPLETED QWEN4 EVALUATION SUITE ($MODEL_ID)"
