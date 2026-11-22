#!/usr/bin/env bash
set -euo pipefail

# Single-Command Reviewer-Defense Ablation Suite (Option A + Option B + Phase 7):
#   - Strictly non-destructive: never overwrites or mutates existing completed model caches!
#   - Option A (Controlled Same-Family Dense GQA Ablation: Qwen/Qwen3-4B):
#       A1: Full matrix (seed_60, dev_60, eval_450, diag_341_strict, diag_491) across all visible GPUs
#       A2: Dense <think> KV cache eviction on Qwen/Qwen3-4B E_hurt (ext_deltanet_blend_evict_kv.json)
#       A3: Live Zero-Token State Surgery (M2-ZeroTok) & Regime-Adaptive M2-Adapt on Qwen/Qwen3-4B
#   - Option B (Direct Published Training-Free External Baselines on eval_450):
#       B1: s1-style Vanilla Budget Forcing (B=250, no Gate-1 bypass, no post-</think> anchor)
#           + Prompt Repetition (x || x; Leviathan et al., 2025) under B0 and B=250
#           on Qwen/Qwen3.5-4B (hybrid DeltaNet) and Qwen/Qwen3-4B (same-family dense GQA)
#   - Stage C: Unified Phase 7 Analysis, Tables/Figures, Anonymity Audit & Atomic GitHub Sync
#
# Usage on GPU Server:
#   CBARR_COLOR=1 bash scripts/run_reviewer_ablations.sh --gpu-boost --hf-home "$HOME/maplecg_nfs/.cbarr_hf_cache" --push

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

OUT_DIR="outputs"
SHARDS_ARG="auto"
WORKERS_PER_GPU="auto"
GPU_IDS=""
DO_PUSH=1
IS_MOCK=0
SKIP_A=0
SKIP_B=0
DENSE_QWEN_MODEL="Qwen/Qwen3-4B"
PRIMARY_HYBRID_MODEL="Qwen/Qwen3.5-4B"

while [ "$#" -gt 0 ]; do
  case "$1" in
    --out-dir) shift; OUT_DIR="$1" ;;
    --shards) shift; SHARDS_ARG="$1" ;;
    --gpu) shift; GPU_IDS="$1" ;;
    --workers-per-gpu) shift; WORKERS_PER_GPU="$1" ;;
    --gpu-boost)
      WORKERS_PER_GPU="max"
      export CBARR_GPU_BOOST=1
      export CBARR_WORKERS_PER_GPU="max"
      ;;
    --hf-home) shift; export HF_HOME="$1" ;;
    --github-token) shift; export GITHUB_TOKEN="$1" ;;
    --hf-token) shift; export HF_TOKEN="$1" ;;
    --dense-model) shift; DENSE_QWEN_MODEL="$1" ;;
    --hybrid-model) shift; PRIMARY_HYBRID_MODEL="$1" ;;
    --push) DO_PUSH=1 ;;
    --no-push) DO_PUSH=0 ;;
    --mock) IS_MOCK=1 ;;
    --skip-a) SKIP_A=1 ;;
    --skip-b) SKIP_B=1 ;;
    *)
      echo "Unknown option: $1" >&2
      exit 1
      ;;
  esac
  shift
done

if [ -x ".venv/bin/python" ]; then
  PY_BIN=".venv/bin/python"
else
  PY_BIN="$(command -v python3 || command -v python)"
fi

export HF_HUB_DISABLE_XET=1
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

if [ -d "./None" ]; then
  rm -rf "./None"
fi
if [ "${HF_HOME:-}" = "None" ]; then
  unset HF_HOME
fi

if [ "$IS_MOCK" -eq 0 ]; then
  RESOLVED_HF_HOME="$("$PY_BIN" -c 'from scripts.gpu_pool import resolve_roomy_hf_home; print(resolve_roomy_hf_home(min_free_gb=20.0) or "")' 2>/dev/null || true)"
  if [ -n "$RESOLVED_HF_HOME" ] && [ "$RESOLVED_HF_HOME" != "None" ]; then
    export HF_HOME="$RESOLVED_HF_HOME"
  fi
  if [ -n "${HF_HOME:-}" ]; then
    mkdir -p "$HF_HOME"
    echo "[reviewer-ablations] Using HF_HOME=${HF_HOME}"
  fi
fi

checkpoint_model() {
  local m_id="$1"
  local label="$2"
  if [ "$IS_MOCK" -ne 0 ]; then
    return 0
  fi
  local push_flags=(--no-git-push)
  if [ "$DO_PUSH" -eq 1 ]; then
    push_flags=(--git-push)
  fi
  "$PY_BIN" scripts/sync_results.py \
    --mode push \
    --repo-dir . \
    --out-dir "$OUT_DIR" \
    --models "$m_id" \
    --no-phase7 \
    --no-ledger \
    --label "$label" \
    "${push_flags[@]}" || echo "[WARN] Non-fatal checkpoint sync warning for ${m_id}"
}

# Step 0: Unpack prior synced compressed caches (*.jsonl.gz -> *.jsonl) without overwriting newer local files
if [ "$IS_MOCK" -eq 0 ] && compgen -G "${OUT_DIR}/*/*_cache.jsonl.gz" >/dev/null; then
  echo "=== [Reviewer Ablations Step 0] Unpacking synced compressed caches ==="
  "$PY_BIN" scripts/sync_results.py --mode unpack --repo-dir . --out-dir "$OUT_DIR"
fi

COMMON_PY_FLAGS=(--out-dir "$OUT_DIR" --shards "$SHARDS_ARG" --workers-per-gpu "$WORKERS_PER_GPU")
if [ -n "$GPU_IDS" ]; then
  COMMON_PY_FLAGS+=(--gpu-ids "$GPU_IDS")
fi
if [ "$IS_MOCK" -eq 1 ]; then
  COMMON_PY_FLAGS+=(--mock)
fi

DENSE_SLUG="${DENSE_QWEN_MODEL//\//__}"
HYBRID_SLUG="${PRIMARY_HYBRID_MODEL//\//__}"

# Option A: Controlled Same-Family Dense GQA Ablation (Qwen/Qwen3-4B)
if [ "$SKIP_A" -eq 0 ]; then
  echo "=== [Option A1: Same-Family Dense GQA Matrix + Section 6] ${DENSE_QWEN_MODEL} ==="
  A1_FLAGS=(
    --part all
    --models "$DENSE_QWEN_MODEL"
    --no-w7
    --no-r6
    --no-ifbench
    --no-unpack
    --skip-preflight
    --skip-smoke
    --out-dir "$OUT_DIR"
    --shards "$SHARDS_ARG"
    --no-push
  )
  [ "$WORKERS_PER_GPU" = "max" ] && A1_FLAGS+=(--gpu-boost)
  [ -n "$GPU_IDS" ] && A1_FLAGS+=(--gpu "$GPU_IDS")
  [ -n "${HF_HOME:-}" ] && A1_FLAGS+=(--hf-home "$HF_HOME")
  [ "$IS_MOCK" -eq 1 ] && A1_FLAGS+=(--mock)
  bash scripts/run_gpu_phases_4_to_6.sh "${A1_FLAGS[@]}"
  checkpoint_model "$DENSE_QWEN_MODEL" "option-a1-matrix-${DENSE_SLUG}"

  echo "=== [Option A2: Dense <think> KV Cache Eviction on E_hurt] ${DENSE_QWEN_MODEL} ==="
  export CBARR_WORKERS_PER_GPU="$WORKERS_PER_GPU"
  KV_FLAGS=(
    --model "$DENSE_QWEN_MODEL"
    --out-dir "$OUT_DIR"
    --evict-think-kv
    --alphas 0.0
    --out-json "${OUT_DIR}/${DENSE_SLUG}/ext_deltanet_blend_evict_kv.json"
    --shards "$SHARDS_ARG"
  )
  [ -n "$GPU_IDS" ] && KV_FLAGS+=(--gpu-ids "$GPU_IDS")
  [ "$IS_MOCK" -eq 1 ] && KV_FLAGS+=(--mock)
  "$PY_BIN" scripts/ext_deltanet_blend.py "${KV_FLAGS[@]}"
  checkpoint_model "$DENSE_QWEN_MODEL" "option-a2-kv-evict-${DENSE_SLUG}"

  echo "=== [Option A3: Live M2-ZeroTok & M2-Adapt] ${DENSE_QWEN_MODEL} ==="
  "$PY_BIN" scripts/ext_m2_state_and_adaptive.py \
    --model "$DENSE_QWEN_MODEL" \
    "${COMMON_PY_FLAGS[@]}"
  checkpoint_model "$DENSE_QWEN_MODEL" "option-a3-state-adapt-${DENSE_SLUG}"
fi

# Option B: Direct Published Training-Free External Baselines (s1 B=250 + Prompt Repetition)
if [ "$SKIP_B" -eq 0 ]; then
  for b_model in "$PRIMARY_HYBRID_MODEL" "$DENSE_QWEN_MODEL"; do
    b_slug="${b_model//\//__}"
    if [ -d "${OUT_DIR}/${b_slug}" ]; then
      echo "=== [Option B: Published External Baselines (s1 B=250, PromptRep)] ${b_model} ==="
      "$PY_BIN" scripts/ext_external_baselines.py \
        --model "$b_model" \
        "${COMMON_PY_FLAGS[@]}"
      checkpoint_model "$b_model" "option-b-ext-baselines-${b_slug}"
    fi
  done
fi

# Stage C: Final Combined Phase 7 Analysis, Tables, Figures, Anonymity Audit & Unified Sync
echo "=== [Stage C: Unified Phase 7 Analysis & Sync] ==="
"$PY_BIN" scripts/analyze_and_plot.py --out-dir "$OUT_DIR"
if [ "$IS_MOCK" -eq 0 ]; then
  bash scripts/check_anonymity.sh
  FINAL_FLAGS=(--mode push --repo-dir . --out-dir "$OUT_DIR" --label "reviewer-ablations-complete")
  if [ "$DO_PUSH" -eq 1 ]; then
    FINAL_FLAGS+=(--git-push --strict)
  else
    FINAL_FLAGS+=(--no-git-push)
  fi
  "$PY_BIN" scripts/sync_results.py "${FINAL_FLAGS[@]}"
fi

echo "=== ALL OPTION A + OPTION B ABLATIONS COMPLETED SUCCESSFULLY ==="
