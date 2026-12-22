#!/usr/bin/env bash
set -euo pipefail

# Turnkey multi-GPU runner for C-BARR external-review GPU controls (v0.9.22).
#
# Runs up to 5 staged review-control experiments across all visible GPUs (e.g. 8x L40),
# writes incremental JSONL caches + JSON summaries per model, logs every stage into
# EXPERIMENT_LOG.md and outputs/experiment_history.jsonl via scripts/log_experiment.py,
# re-runs CPU audits + table/figure generation, and pushes compressed caches via
# scripts/sync_results.py.
#
# Usage:
#   CBARR_COLOR=1 bash scripts/run_gpu_review_controls.sh --push
#   CBARR_COLOR=1 bash scripts/run_gpu_review_controls.sh --stage 1 --push
#   CBARR_COLOR=1 bash scripts/run_gpu_review_controls.sh --stage 1,2 --models "Qwen/Qwen3.5-4B Qwen/Qwen3-4B" --push
#   bash scripts/run_gpu_review_controls.sh --dry-run
#   bash scripts/run_gpu_review_controls.sh --mock --out-dir /tmp/cbarr_mock_rc --no-push
#
# Stages:
#   1 : forced_close_b1b        (5 anchors eval_450 + 6 models MATH-500)
#   2 : counterfactual_controls (Dense C-Close, Placebo Bridge, Collateral-Harm n=100, Qwen4 KV-only no-conv)
#   3 : surgery_retention       (Hybrid Blend & Conv+KV alpha sweep on n=100 GSM8K-Hard + MATH-500 L4-L5)
#   4 : strict341_alpha         (Zero-leakage alpha selection on disjoint diag_341_strict + dev_60 -> eval_450)
#   5 : official_sampling       (3-seed official model-card sampling sweep across 5 anchors)

export PYTHONUNBUFFERED=1
export TRITON_DEFAULT_FP_FUSION="${TRITON_DEFAULT_FP_FUSION:-1}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

STAGES_ARG="all"
MODELS_OVERRIDE=""
OUT_DIR="outputs"
FIG_DIR="paper/figures"
SHARDS_ARG="auto"
GPU_IDS=""
DTYPE_ARG="auto"
SEEDS_ARG="42,43,44"
HF_HOME_ARG="auto"
OFFLINE_MODE=0
IS_MOCK=0
DRY_RUN=0
DO_PUSH=0
SKIP_UNPACK=0
SKIP_ANALYZE=0
LIMIT_ARG=0
RUN_ID="${CBARR_RUN_ID:-rc_$(date -u +%Y%m%dT%H%M%SZ)}"

ORIG_CMD="$0 $*"

while [ "$#" -gt 0 ]; do
  case "$1" in
    --stage|--stages) STAGES_ARG="$2"; shift 2 ;;
    --models)         MODELS_OVERRIDE="$2"; shift 2 ;;
    --out-dir)        OUT_DIR="$2"; shift 2 ;;
    --fig-dir)        FIG_DIR="$2"; shift 2 ;;
    --shards)         SHARDS_ARG="$2"; shift 2 ;;
    --gpu|--gpu-ids)  GPU_IDS="$2"; shift 2 ;;
    --dtype)          DTYPE_ARG="$2"; shift 2 ;;
    --seeds)          SEEDS_ARG="$2"; shift 2 ;;
    --hf-home)        HF_HOME_ARG="$2"; shift 2 ;;
    --run-id)         RUN_ID="$2"; shift 2 ;;
    --limit)          LIMIT_ARG="$2"; shift 2 ;;
    --offline)        OFFLINE_MODE=1; shift ;;
    --mock)           IS_MOCK=1; shift ;;
    --dry-run)        DRY_RUN=1; shift ;;
    --push)           DO_PUSH=1; shift ;;
    --no-push)        DO_PUSH=0; shift ;;
    --skip-unpack)    SKIP_UNPACK=1; shift ;;
    --skip-analyze)   SKIP_ANALYZE=1; shift ;;
    -h|--help)
      sed -n '4,26p' "$0"
      exit 0
      ;;
    *)
      echo "[error] Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

# Auto-detect roomy NFS HuggingFace cache when available (matches run_gpu_phases_4_to_6.sh)
if [ "$HF_HOME_ARG" = "auto" ]; then
  if [ -n "${HF_HOME:-}" ]; then
    HF_HOME_ARG="$HF_HOME"
  elif [ -d "/home/nguyenpk/maplecg_nfs/.cbarr_hf_cache" ]; then
    HF_HOME_ARG="/home/nguyenpk/maplecg_nfs/.cbarr_hf_cache"
  elif [ -d "/home/nguyenpk/maplecg_nfs" ]; then
    HF_HOME_ARG="/home/nguyenpk/maplecg_nfs/.cbarr_hf_cache"
  else
    HF_HOME_ARG=""
  fi
fi
if [ -n "$HF_HOME_ARG" ]; then
  mkdir -p "$HF_HOME_ARG" 2>/dev/null || true
  export HF_HOME="$HF_HOME_ARG"
fi
if [ "$OFFLINE_MODE" -eq 1 ]; then
  export HF_HUB_OFFLINE=1
fi

LOG_DIR="${OUT_DIR}/logs"
mkdir -p "$LOG_DIR"
MASTER_LOG="${LOG_DIR}/review_controls_${RUN_ID}.log"
TIMINGS_FILE="${LOG_DIR}/review_controls_${RUN_ID}_timings.tsv"
: > "$TIMINGS_FILE"

# Default model rosters per stage (ordered fast-to-large so early checkpoints land quickly)
ANCHOR_MODELS=(
  "Qwen/Qwen3.5-4B"
  "Qwen/Qwen3-4B"
  "HuggingFaceTB/SmolLM3-3B"
  "nvidia/NVIDIA-Nemotron-Nano-9B-v2"
  "Qwen/Qwen4-35B-A3B-FP8"
)
MATH_EXTRA_MODELS=(
  "Qwen/Qwen3.5-9B"
)
HYBRID_MODELS=(
  "Qwen/Qwen3.5-4B"
  "nvidia/NVIDIA-Nemotron-Nano-9B-v2"
  "Qwen/Qwen4-35B-A3B-FP8"
)

if [ -n "$MODELS_OVERRIDE" ]; then
  read -r -a CUSTOM_MODELS <<< "$MODELS_OVERRIDE"
  ANCHOR_MODELS=("${CUSTOM_MODELS[@]}")
  MATH_EXTRA_MODELS=()
  HYBRID_MODELS=()
  for m in "${CUSTOM_MODELS[@]}"; do
    case "$(echo "$m" | tr '[:upper:]' '[:lower:]')" in
      *qwen3.5*|*qwen4*|*nemotron*) HYBRID_MODELS+=("$m") ;;
    esac
  done
fi

stage_enabled() {
  local s="$1"
  [ "$STAGES_ARG" = "all" ] && return 0
  echo ",${STAGES_ARG}," | grep -q ",${s},"
}

log_ledger() {
  local status="$1"
  local loop_name="$2"
  local notes="$3"
  if [ "$DRY_RUN" -eq 1 ] || [ "$IS_MOCK" -eq 1 ]; then
    return 0
  fi
  python3 scripts/log_experiment.py \
    --run-id "$RUN_ID" \
    --status "$status" \
    --command "$ORIG_CMD" \
    --out-dir "$OUT_DIR" \
    --timings-file "$TIMINGS_FILE" \
    --log-file "$MASTER_LOG" \
    --loop-name "$loop_name" \
    --notes "$notes" \
    --upsert || true
}

push_checkpoint() {
  local label="$1"
  shift
  local models_csv="$*"
  if [ "$DO_PUSH" -ne 1 ] || [ "$DRY_RUN" -eq 1 ] || [ "$IS_MOCK" -eq 1 ]; then
    return 0
  fi
  echo "[sync] Packing and pushing review-control artifacts (label=${label}) ..."
  if [ -n "$models_csv" ]; then
    # shellcheck disable=SC2086
    python3 scripts/sync_results.py --mode push --out-dir "$OUT_DIR" --models $models_csv --label "$label" --git-push || true
  else
    python3 scripts/sync_results.py --mode push --out-dir "$OUT_DIR" --label "$label" --git-push || true
  fi
}

run_control_for_model() {
  local stage_num="$1"
  local control_name="$2"
  local model_id="$3"
  local slug
  slug="$(echo "$model_id" | sed 's|/|__|g')"
  local stage_log="${LOG_DIR}/review_controls_${RUN_ID}_s${stage_num}_${control_name}_${slug}.log"

  local cmd=(
    python3 scripts/ext_review_controls.py
    --control "$control_name"
    --model "$model_id"
    --out-dir "$OUT_DIR"
    --dtype "$DTYPE_ARG"
    --shards "$SHARDS_ARG"
    --seeds "$SEEDS_ARG"
  )
  [ -n "$GPU_IDS" ] && cmd+=(--gpu-ids "$GPU_IDS")
  [ "$OFFLINE_MODE" -eq 1 ] && cmd+=(--offline)
  [ "$IS_MOCK" -eq 1 ] && cmd+=(--mock)
  [ "$LIMIT_ARG" -gt 0 ] && cmd+=(--limit "$LIMIT_ARG")

  echo "------------------------------------------------------------------------------"
  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] Stage ${stage_num} (${control_name}) :: ${model_id}"
  echo "  CMD: ${cmd[*]}"
  echo "  LOG: ${stage_log}"
  if [ "$DRY_RUN" -eq 1 ]; then
    return 0
  fi

  local t0 t1 dur
  t0="$(date +%s)"
  if "${cmd[@]}" 2>&1 | tee "$stage_log" | tee -a "$MASTER_LOG"; then
    t1="$(date +%s)"
    dur=$((t1 - t0))
    printf "Stage%s_%s_%s\tPASS\t%s\n" "$stage_num" "$control_name" "$slug" "$dur" >> "$TIMINGS_FILE"
    log_ledger "RUNNING" "ReviewControl-S${stage_num}:${control_name}:${slug}" "Completed ${control_name} on ${model_id} in ${dur}s"
  else
    t1="$(date +%s)"
    dur=$((t1 - t0))
    printf "Stage%s_%s_%s\tFAIL\t%s\n" "$stage_num" "$control_name" "$slug" "$dur" >> "$TIMINGS_FILE"
    log_ledger "FAILED" "ReviewControl-S${stage_num}:${control_name}:${slug}" "Failed ${control_name} on ${model_id} after ${dur}s (see ${stage_log})"
    return 1
  fi
}

echo "=============================================================================="
echo ">>> [C-BARR GPU REVIEW CONTROLS SUITE] Run ID: ${RUN_ID}"
echo "=============================================================================="
echo "  Stages     : ${STAGES_ARG}"
echo "  Out Dir    : ${OUT_DIR}"
echo "  Shards     : ${SHARDS_ARG} (gpu_ids=${GPU_IDS:-auto})"
echo "  Seeds      : ${SEEDS_ARG}"
echo "  HF_HOME    : ${HF_HOME:-default}"
echo "  Auto-Push  : ${DO_PUSH} | Mock: ${IS_MOCK} | Dry-Run: ${DRY_RUN}"
echo "  Master Log : ${MASTER_LOG}"
if command -v nvidia-smi >/dev/null 2>&1; then
  echo "--- nvidia-smi ---"
  nvidia-smi --query-gpu=index,name,memory.total,memory.free,utilization.gpu --format=csv,noheader || true
fi
echo "=============================================================================="

# Step 0: Unpack synced item-level caches so forced_close / counterfactual / retention can reuse cached t_think
if [ "$SKIP_UNPACK" -eq 0 ] && [ "$DRY_RUN" -eq 0 ] && [ "$IS_MOCK" -eq 0 ]; then
  echo "[Step 0] Unpacking repo gzip caches into ${OUT_DIR} ..."
  python3 scripts/sync_results.py --mode unpack --out-dir "$OUT_DIR" 2>&1 | tee -a "$MASTER_LOG"
fi

log_ledger "RUNNING" "ReviewControls-Start" "Started GPU review controls suite (stages=${STAGES_ARG})"

# Stage 1: Forced-Close B1b (5 anchors eval_450 + MATH-500, plus Q3.5-9B MATH-500)
if stage_enabled 1; then
  STAGE1_MODELS=("${ANCHOR_MODELS[@]}" "${MATH_EXTRA_MODELS[@]}")
  for m in "${STAGE1_MODELS[@]}"; do
    run_control_for_model 1 "forced_close_b1b" "$m"
  done
  push_checkpoint "rc-s1-forced-close-${RUN_ID}" "${STAGE1_MODELS[*]}"
fi

# Stage 2: Counterfactual Controls (Dense C-Close, Placebo Bridge, Collateral-Harm n=100, Qwen4 KV-only no-conv)
if stage_enabled 2; then
  for m in "${ANCHOR_MODELS[@]}"; do
    run_control_for_model 2 "counterfactual_controls" "$m"
  done
  push_checkpoint "rc-s2-counterfactual-${RUN_ID}" "${ANCHOR_MODELS[*]}"
fi

# Stage 3: Hybrid State-Surgery Reasoning Retention (n=100 GSM8K-Hard + MATH-500 L4-L5)
if stage_enabled 3; then
  for m in "${HYBRID_MODELS[@]}"; do
    run_control_for_model 3 "surgery_retention" "$m"
  done
  push_checkpoint "rc-s3-surgery-retention-${RUN_ID}" "${HYBRID_MODELS[*]}"
fi

# Stage 4: Zero-Leakage Disjoint strict341 + dev_60 Alpha Selection -> eval_450
if stage_enabled 4; then
  for m in "${HYBRID_MODELS[@]}"; do
    run_control_for_model 4 "strict341_alpha" "$m"
  done
  push_checkpoint "rc-s4-strict341-alpha-${RUN_ID}" "${HYBRID_MODELS[*]}"
fi

# Stage 5: 3-Seed Official Model-Card Sampling Sweep
if stage_enabled 5; then
  for m in "${ANCHOR_MODELS[@]}"; do
    run_control_for_model 5 "official_sampling" "$m"
  done
  push_checkpoint "rc-s5-official-sampling-${RUN_ID}" "${ANCHOR_MODELS[*]}"
fi

# Final Step: Refresh CPU audits, tables, and figures + push final bundle
if [ "$SKIP_ANALYZE" -eq 0 ] && [ "$DRY_RUN" -eq 0 ] && [ "$IS_MOCK" -eq 0 ]; then
  echo "[Final] Running CPU review audit & Phase 7 analysis ..."
  python3 scripts/cpu_review_audit.py --out-dir "$OUT_DIR" 2>&1 | tee -a "$MASTER_LOG"
  python3 scripts/analyze_and_plot.py --out-dir "$OUT_DIR" --fig-dir "$FIG_DIR" --n-boot 10000 2>&1 | tee -a "$MASTER_LOG"
fi

log_ledger "PASSED" "ReviewControls-Complete" "Completed GPU review controls suite (stages=${STAGES_ARG})"
push_checkpoint "rc-final-${RUN_ID}" ""

echo "=============================================================================="
echo ">>> [C-BARR GPU REVIEW CONTROLS SUITE] COMPLETE (${RUN_ID})"
echo "=============================================================================="
