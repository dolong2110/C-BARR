#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Single-Command End-to-End A-Z Runner (ALL 8 Models + All Ablations + Qwen 4)
# ==============================================================================
# Runs the entire C-BARR benchmark suite in one command on multi-GPU servers
# (auto-detects ~/maplecg_nfs/.cbarr_hf_cache on laozhi when HF_HOME is unset):
#   Stage 1/5: Base A-Z (run_gpu_phases_4_to_6.sh)
#              Qwen3.5 (0.8B, 2B, 4B, 9B) + SmolLM3-3B + W7 + B512 + IFBench-4B + R6-4B
#   Stage 2/5: Spotlight Upgrades (run_spotlight_upgrades.sh)
#              M2-ZeroTok/M2-Adapt (5 models), SmolLM3 IFBench + R6, MATH-500
#   Stage 3/5: Reviewer Ablations (run_reviewer_ablations.sh)
#              Qwen3-4B (same-family dense + KV eviction) + s1_250 & PromptRep
#   Stage 4/5: Spotlight v0.7 (run_gpu_spotlight_v07.sh)
#              v0.7 ZeroTok/Adapt+State + live latency, 3-anchor symmetry, PromptRep comp,
#              LLM-paraphrase MLP, dense KV-evicted R6, & Nemotron-Nano-9B-v2 (Mamba-2)
#   Stage 5/5: Qwen 4 Suite (run_gpu_qwen4.sh)
#              Qwen/Qwen4-35B-A3B-FP8 (or --qwen4-bf16 / --qwen4-model <id>):
#              matrix, DeltaNet+QSA+PLE surgery, M2-ZeroTok/Adapt+State, external baselines,
#              IFBench, MATH-500, Prefill MLP, optional sampling, & unified Phase 7 across ALL 8 models
#
# Usage on laozhi (8x NVIDIA L40):
#   GITHUB_TOKEN="<pat>" CBARR_COLOR=1 bash scripts/run_all_a_to_z.sh --gpu-boost --push
#   CBARR_COLOR=1 bash scripts/run_all_a_to_z.sh --gpu-boost --no-push
#   CBARR_COLOR=1 bash scripts/run_all_a_to_z.sh --gpu-boost --offload-ple-cpu --push
#   CBARR_COLOR=1 bash scripts/run_all_a_to_z.sh --gpu 0,1,2,3 --no-push
#
# Opt-out / scope flags:
#   --base-only              Run Stage 1 only (automatically enabled when --models/--model is passed)
#   --full                   Force all 5 stages even if extra scoping flags are provided
#   --no-spotlight           Skip Stage 2 (run_spotlight_upgrades.sh)
#   --no-reviewer            Skip Stage 3 (run_reviewer_ablations.sh)
#   --no-v07                 Skip Stage 4 (run_gpu_spotlight_v07.sh)
#   --no-qwen4               Skip Stage 5 (run_gpu_qwen4.sh)
#   --qwen4-fp8              Use Qwen/Qwen4-35B-A3B-FP8 in Stage 5 (default)
#   --qwen4-bf16             Use full BF16 Qwen/Qwen4-35B-A3B in Stage 5
#   --qwen4-model <id>       Use custom Qwen 4 checkpoint in Stage 5
#   --offload-ple-cpu        Offload Qwen 4's 20.5B PLE table to host CPU RAM
#   --qwen4-reasoning-effort <low|high|xhigh>
#   --with-qwen4-sampling / --no-qwen4-sampling
#   --backend <auto|vllm|sglang|hf>   Inference backend for Stage 5 Qwen 4 (default: auto)
#   --mtp                             Enable Qwen 4 MTP speculative decoding under vLLM
#   --vllm-concurrency <N>            Client-side request concurrency for vLLM/SGLang
#   --install-vllm                    Auto-install vLLM if missing before Stage 5
#   --install-mamba-ssm      Install mamba-ssm fast kernel before Nemotron stage
# ==============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "$REPO_ROOT"

BASE_ARGS=()
OUT_DIR="outputs"
DATA_DIR="data"
FIG_DIR="paper/figures"
SHARDS_ARG="auto"
WORKERS_PER_GPU="auto"
GPU_IDS=""
HF_HOME_ARG="${HF_HOME:-}"
GPU_BOOST=0
IS_MOCK=0
OFFLINE=0
DO_PUSH=1
HAS_CUSTOM_MODELS=0
FORCE_FULL=0
BASE_ONLY=0
RUN_SPOTLIGHT=1
RUN_REVIEWER=1
RUN_V07=1
RUN_QWEN4=1
QWEN4_MODEL="Qwen/Qwen4-35B-A3B-FP8"
OFFLOAD_PLE_CPU=0
QWEN4_REASONING_EFFORT=""
QWEN4_SAMPLING="auto"
INSTALL_MAMBA_SSM=0
QWEN4_BACKEND="auto"
QWEN4_MTP=0
QWEN4_VLLM_CONCURRENCY=0
INSTALL_VLLM=0

while [ "$#" -gt 0 ]; do
  case "$1" in
    --base-only) BASE_ONLY=1; shift ;;
    --full) FORCE_FULL=1; BASE_ONLY=0; shift ;;
    --no-spotlight) RUN_SPOTLIGHT=0; shift ;;
    --no-reviewer) RUN_REVIEWER=0; shift ;;
    --no-v07) RUN_V07=0; shift ;;
    --no-qwen4) RUN_QWEN4=0; shift ;;
    --qwen4-fp8) QWEN4_MODEL="Qwen/Qwen4-35B-A3B-FP8"; shift ;;
    --qwen4-bf16) QWEN4_MODEL="Qwen/Qwen4-35B-A3B"; shift ;;
    --qwen4-model) QWEN4_MODEL="$2"; shift 2 ;;
    --offload-ple-cpu) OFFLOAD_PLE_CPU=1; shift ;;
    --qwen4-reasoning-effort) QWEN4_REASONING_EFFORT="$2"; shift 2 ;;
    --with-qwen4-sampling) QWEN4_SAMPLING="on"; shift ;;
    --no-qwen4-sampling) QWEN4_SAMPLING="off"; shift ;;
    --backend) QWEN4_BACKEND="$2"; shift 2 ;;
    --mtp|--enable-mtp) QWEN4_MTP=1; shift ;;
    --vllm-concurrency|--concurrency) QWEN4_VLLM_CONCURRENCY="$2"; shift 2 ;;
    --install-vllm) INSTALL_VLLM=1; shift ;;
    --install-mamba-ssm) INSTALL_MAMBA_SSM=1; shift ;;
    --gpu-boost)
      GPU_BOOST=1
      WORKERS_PER_GPU="max"
      BASE_ARGS+=("$1")
      shift
      ;;
    --gpu|--gpu-ids)
      GPU_IDS="$2"
      BASE_ARGS+=("--gpu" "$2")
      shift 2
      ;;
    --shards)
      SHARDS_ARG="$2"
      BASE_ARGS+=("$1" "$2")
      shift 2
      ;;
    --workers-per-gpu)
      WORKERS_PER_GPU="$2"
      BASE_ARGS+=("$1" "$2")
      shift 2
      ;;
    --out-dir)
      OUT_DIR="$2"
      BASE_ARGS+=("$1" "$2")
      shift 2
      ;;
    --data-dir)
      DATA_DIR="$2"
      BASE_ARGS+=("$1" "$2")
      shift 2
      ;;
    --fig-dir)
      FIG_DIR="$2"
      BASE_ARGS+=("$1" "$2")
      shift 2
      ;;
    --hf-home)
      HF_HOME_ARG="$2"
      BASE_ARGS+=("$1" "$2")
      shift 2
      ;;
    --github-token)
      export GITHUB_TOKEN="$2"
      BASE_ARGS+=("$1" "$2")
      shift 2
      ;;
    --hf-token)
      export HF_TOKEN="$2"
      BASE_ARGS+=("$1" "$2")
      shift 2
      ;;
    --models|--model)
      HAS_CUSTOM_MODELS=1
      BASE_ARGS+=("$1" "$2")
      shift 2
      ;;
    --mock)
      IS_MOCK=1
      BASE_ARGS+=("$1")
      shift
      ;;
    --offline)
      OFFLINE=1
      BASE_ARGS+=("$1")
      shift
      ;;
    --push)
      DO_PUSH=1
      BASE_ARGS+=("$1")
      shift
      ;;
    --no-push)
      DO_PUSH=0
      BASE_ARGS+=("$1")
      shift
      ;;
    -h|--help)
      sed -n '3,44p' "$0"
      exit 0
      ;;
    *)
      BASE_ARGS+=("$1")
      shift
      ;;
  esac
done

# Auto-use roomy NFS cache on laozhi if present and HF_HOME was not explicitly set
if [ "$IS_MOCK" -eq 0 ] && [ -z "$HF_HOME_ARG" ] && [ -d "$HOME/maplecg_nfs" ]; then
  HF_HOME_ARG="$HOME/maplecg_nfs/.cbarr_hf_cache"
  mkdir -p "$HF_HOME_ARG"
  export HF_HOME="$HF_HOME_ARG"
  BASE_ARGS+=(--hf-home "$HF_HOME_ARG")
elif [ -n "$HF_HOME_ARG" ]; then
  export HF_HOME="$HF_HOME_ARG"
fi

# Preserve fast single-model / custom-model scoping unless --full was explicitly requested
if [ "$HAS_CUSTOM_MODELS" -eq 1 ] && [ "$FORCE_FULL" -eq 0 ]; then
  BASE_ONLY=1
fi

# Stage 1/5: Base A-Z Suite (Qwen3.5 0.8B/2B/4B/9B + SmolLM3-3B + W7 + B512 + IFBench-4B + R6-4B)
if [ "$BASE_ONLY" -eq 1 ]; then
  exec bash "${SCRIPT_DIR}/run_gpu_phases_4_to_6.sh" \
    --part all \
    --setup-mode auto \
    --shards auto \
    --auto-9b \
    --with-w7 \
    --auto-b512 \
    --auto-r6 \
    --commit \
    --push \
    ${BASE_ARGS[@]+"${BASE_ARGS[@]}"}
fi

echo "=============================================================================="
echo ">>> [C-BARR A-Z FULL SUITE] Running ALL 5 stages (8 models incl. $QWEN4_MODEL)"
echo "=============================================================================="

bash "${SCRIPT_DIR}/run_gpu_phases_4_to_6.sh" \
  --part all \
  --setup-mode auto \
  --shards auto \
  --auto-9b \
  --with-w7 \
  --auto-b512 \
  --auto-r6 \
  --commit \
  --push \
  ${BASE_ARGS[@]+"${BASE_ARGS[@]}"}

SHARED_EXT_FLAGS=(--out-dir "$OUT_DIR" --shards "$SHARDS_ARG" --workers-per-gpu "$WORKERS_PER_GPU")
[ "$GPU_BOOST" -eq 1 ] && SHARED_EXT_FLAGS+=(--gpu-boost)
[ -n "$GPU_IDS" ] && SHARED_EXT_FLAGS+=(--gpu "$GPU_IDS")
[ -n "$HF_HOME_ARG" ] && SHARED_EXT_FLAGS+=(--hf-home "$HF_HOME_ARG")
[ "$IS_MOCK" -eq 1 ] && SHARED_EXT_FLAGS+=(--mock)
if [ "$DO_PUSH" -eq 1 ]; then
  SHARED_EXT_FLAGS+=(--push)
else
  SHARED_EXT_FLAGS+=(--no-push)
fi

# Stage 2/5: Spotlight Upgrades (U1 M2-ZeroTok/M2-Adapt, U2 SmolLM3 IFBench+R6, U3 MATH-500)
if [ "$RUN_SPOTLIGHT" -eq 1 ]; then
  echo ">>> [C-BARR A-Z 2/5] Spotlight Upgrades (U1 + U2 + U3)"
  bash "${SCRIPT_DIR}/run_spotlight_upgrades.sh" "${SHARED_EXT_FLAGS[@]}"
fi

# Stage 3/5: Reviewer Ablations (Qwen3-4B same-family dense + s1_250 & PromptRep)
if [ "$RUN_REVIEWER" -eq 1 ]; then
  echo ">>> [C-BARR A-Z 3/5] Reviewer Ablations (Qwen3-4B + External Baselines)"
  bash "${SCRIPT_DIR}/run_reviewer_ablations.sh" "${SHARED_EXT_FLAGS[@]}"
fi

# Stage 4/5: Spotlight v0.7 (v0.7 ZeroTok/Adapt+State, 3-anchor symmetry, LLM-para MLP, R6, Nemotron-Nano-9B-v2)
if [ "$RUN_V07" -eq 1 ]; then
  echo ">>> [C-BARR A-Z 4/5] Spotlight v0.7 + Nemotron-Nano-9B-v2 (Mamba-2)"
  V07_FLAGS=("${SHARED_EXT_FLAGS[@]}" --data-dir "$DATA_DIR" --fig-dir "$FIG_DIR")
  [ "$INSTALL_MAMBA_SSM" -eq 1 ] && V07_FLAGS+=(--install-mamba-ssm)
  [ "$OFFLINE" -eq 1 ] && V07_FLAGS+=(--offline)
  bash "${SCRIPT_DIR}/run_gpu_spotlight_v07.sh" "${V07_FLAGS[@]}"
fi

# Stage 5/5: Qwen 4 Suite (Qwen/Qwen4-35B-A3B-FP8 or BF16) + Unified Phase 7 Analysis across ALL 8 models
if [ "$RUN_QWEN4" -eq 1 ]; then
  echo ">>> [C-BARR A-Z 5/5] Qwen 4 Suite ($QWEN4_MODEL) + Final Unified Phase 7"
  Q4_FLAGS=(
    --model "$QWEN4_MODEL"
    --out-dir "$OUT_DIR"
    --data-dir "$DATA_DIR"
    --shards "$SHARDS_ARG"
    --workers-per-gpu "$WORKERS_PER_GPU"
    --backend "$QWEN4_BACKEND"
  )
  [ "$GPU_BOOST" -eq 1 ] && Q4_FLAGS+=(--gpu-boost)
  [ -n "$GPU_IDS" ] && Q4_FLAGS+=(--gpu "$GPU_IDS")
  [ -n "$HF_HOME_ARG" ] && Q4_FLAGS+=(--hf-home "$HF_HOME_ARG")
  [ "$OFFLOAD_PLE_CPU" -eq 1 ] && Q4_FLAGS+=(--offload-ple-cpu)
  [ -n "$QWEN4_REASONING_EFFORT" ] && Q4_FLAGS+=(--reasoning-effort "$QWEN4_REASONING_EFFORT")
  [ "$QWEN4_MTP" -eq 1 ] && Q4_FLAGS+=(--mtp)
  [ "$QWEN4_VLLM_CONCURRENCY" -gt 0 ] && Q4_FLAGS+=(--concurrency "$QWEN4_VLLM_CONCURRENCY")
  [ "$INSTALL_VLLM" -eq 1 ] && Q4_FLAGS+=(--install-vllm)
  if [ "$QWEN4_SAMPLING" = "on" ] || { [ "$QWEN4_SAMPLING" = "auto" ] && [ "$IS_MOCK" -eq 0 ]; }; then
    Q4_FLAGS+=(--with-sampling)
  fi
  [ "$OFFLINE" -eq 1 ] && Q4_FLAGS+=(--offline)
  [ "$IS_MOCK" -eq 1 ] && Q4_FLAGS+=(--mock --stages "matrix,blend,m2ext,external,math500,mlp,analyze")
  if [ "$DO_PUSH" -eq 1 ]; then
    Q4_FLAGS+=(--push)
  else
    Q4_FLAGS+=(--no-push)
  fi
  bash "${SCRIPT_DIR}/run_gpu_qwen4.sh" "${Q4_FLAGS[@]}"
fi

echo "=============================================================================="
echo ">>> [C-BARR A-Z FULL SUITE] ALL STAGES COMPLETE!"
echo "=============================================================================="
