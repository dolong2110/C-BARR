#!/usr/bin/env bash
set -euo pipefail

# C-BARR v0.7 Spotlight Upgrade Suite (Tracks E -> C -> D -> F -> B -> A -> analyze)
# Hardened for 8x NVIDIA L40 servers (e.g., laozhi with cramped $HOME and roomy ~/maplecg_nfs).
#
# Tracks:
#   E: Upgraded M2-ZeroTok (strict B=0 prec + hybrid conflict Conv+KV), dev_60-calibrated
#      M2_Adapt_State, and true single-pass M2-ZeroTok wall-clock latency benchmarking
#   C: Symmetric 3-anchor matrix (SmolLM3-3B external baselines + composition; Qwen3-4B IFBench & MATH-500)
#   D: Empirical C-BARR + PromptRep(B=0) composition (Qwen3.5-4B, Qwen3-4B)
#   F: Verified LLM-paraphrased IFEval stress test (Qwen3.5-9B paraphraser -> Prefill MLP)
#   B: Fixed pre-warper Shannon entropy + dense KV-evicted 3-seed T=0.6 stochastic sweep
#   A: 2nd Hybrid SSM family (nvidia/NVIDIA-Nemotron-Nano-9B-v2: Mamba-2 + Attention)
#      full matrix, Mamba-2 state surgery, M2-ZeroTok/Adapt, external baselines, IFBench, MATH-500
#   analyze: Full 10k-bootstrap analyze_and_plot.py + anonymity audit + sync_results.py push
#
# Example usage on laozhi (8x L40):
#   CBARR_COLOR=1 bash scripts/run_gpu_spotlight_v07.sh --gpu-boost --hf-home "$HOME/maplecg_nfs/.cbarr_hf_cache" --install-mamba-ssm --push
#   bash scripts/run_gpu_spotlight_v07.sh --mock --out-dir /tmp/cbarr_v07_mock/out --data-dir data

export PYTHONUNBUFFERED=1
export TRITON_DEFAULT_FP_FUSION="${TRITON_DEFAULT_FP_FUSION:-1}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON_BIN="${PYTHON_BIN:-}"
if [ -z "$PYTHON_BIN" ]; then
  if [ -x "$ROOT/.venv/bin/python" ]; then
    PYTHON_BIN="$ROOT/.venv/bin/python"
  else
    PYTHON_BIN="$(command -v python3 || command -v python)"
  fi
fi

PART="all"
SHARDS="auto"
WORKERS_PER_GPU="${CBARR_WORKERS_PER_GPU:-auto}"
GPU_IDS=""
OUT_DIR="outputs"
DATA_DIR="data"
FIG_DIR="paper/figures"
TABLE_DIR="paper/tables"
NEMOTRON_MODEL="nvidia/NVIDIA-Nemotron-Nano-9B-v2"
PARAPHRASE_MODEL="Qwen/Qwen3.5-9B"
R6_SEEDS="42 43 44"
LATENCY_LIMIT="90"
REFRESH_R6="auto"
REFRESH_LATENCY=0
INSTALL_MAMBA_SSM=0
IS_MOCK=0
OFFLINE=0
AUTO_COMMIT=0
AUTO_PUSH=0
GIT_BRANCH=""
HF_HOME_ARG=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --part) PART="$2"; shift 2 ;;
    --shards) SHARDS="$2"; shift 2 ;;
    --workers-per-gpu) WORKERS_PER_GPU="$2"; shift 2 ;;
    --gpu-boost)
      WORKERS_PER_GPU="max"
      export CBARR_GPU_BOOST=1
      export CBARR_WORKERS_PER_GPU="max"
      shift
      ;;
    --gpu) GPU_IDS="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --data-dir) DATA_DIR="$2"; shift 2 ;;
    --fig-dir) FIG_DIR="$2"; shift 2 ;;
    --table-dir) TABLE_DIR="$2"; shift 2 ;;
    --nemotron-model) NEMOTRON_MODEL="$2"; shift 2 ;;
    --paraphrase-model) PARAPHRASE_MODEL="$2"; shift 2 ;;
    --r6-seeds) R6_SEEDS="$2"; shift 2 ;;
    --latency-limit) LATENCY_LIMIT="$2"; shift 2 ;;
    --refresh-r6) REFRESH_R6="on"; shift ;;
    --no-refresh-r6) REFRESH_R6="off"; shift ;;
    --refresh-latency) REFRESH_LATENCY=1; shift ;;
    --install-mamba-ssm) INSTALL_MAMBA_SSM=1; shift ;;
    --mock) IS_MOCK=1; shift ;;
    --offline) OFFLINE=1; shift ;;
    --hf-home) HF_HOME_ARG="$2"; shift 2 ;;
    --hf-token) export HF_TOKEN="$2"; shift 2 ;;
    --github-token) export GITHUB_TOKEN="$2"; shift 2 ;;
    --commit) AUTO_COMMIT=1; shift ;;
    --push) AUTO_COMMIT=1; AUTO_PUSH=1; shift ;;
    --no-push) AUTO_PUSH=0; shift ;;
    --branch) GIT_BRANCH="$2"; shift 2 ;;
    -h|--help)
      sed -n '4,22p' "$0"
      exit 0
      ;;
    *)
      echo "[error] Unknown flag: $1" >&2
      exit 2
      ;;
  esac
done

if [ -n "$GPU_IDS" ]; then
  export CUDA_VISIBLE_DEVICES="$GPU_IDS"
fi
if [ -n "$HF_HOME_ARG" ]; then
  export HF_HOME="$HF_HOME_ARG"
fi
if [ "${HF_HOME:-}" = "None" ]; then
  unset HF_HOME
fi
if [ "$OFFLINE" = "1" ]; then
  export HF_HUB_OFFLINE=1
  export TRANSFORMERS_OFFLINE=1
fi

# Auto-relocate HF_HOME onto a roomy mount (e.g. ~/maplecg_nfs) on live GPU nodes.
# Keep TRITON_CACHE_DIR and TMPDIR local so flash-linear-attention (fla) reuses local
# compiled CUDA/Triton kernels without NFS JIT lock stalls.
if [ "$IS_MOCK" = "0" ]; then
  if [ -z "${HF_HOME:-}" ]; then
    RESOLVED_HF_HOME="$("$PYTHON_BIN" -c 'from scripts.gpu_pool import resolve_roomy_hf_home; print(resolve_roomy_hf_home(min_free_gb=20.0) or "")' 2>/dev/null || true)"
    if [ -n "$RESOLVED_HF_HOME" ] && [ "$RESOLVED_HF_HOME" != "None" ]; then
      export HF_HOME="$RESOLVED_HF_HOME"
    fi
  fi
  if [ -n "${HF_HOME:-}" ]; then
    mkdir -p "${HF_HOME}/hub" 2>/dev/null || true
    export HF_HUB_CACHE="${HF_HOME}/hub"
    echo "[spotlight-v07] Using roomy HF_HOME=${HF_HOME} (local Triton/TMPDIR preserved)"
  fi
fi

REPO_VERSION="$(cat "$ROOT/VERSION" 2>/dev/null | tr -d '[:space:]' || echo "0.7.2")"
mkdir -p "$ROOT/logs" 2>/dev/null || true

slug_of() {
  echo "${1//\//__}"
}

banner() {
  echo ""
  echo "================================================================================"
  echo ">>> [C-BARR v${REPO_VERSION} Spotlight] $1"
  echo "================================================================================"
}

checkpoint_sync() {
  local label="$1"
  shift
  if [ "$IS_MOCK" = "1" ] || [ "$AUTO_COMMIT" = "0" ]; then
    return 0
  fi
  local flags=(--mode push --repo-dir . --out-dir "$OUT_DIR" --no-phase7 --no-ledger --label "$label")
  if [ "$#" -gt 0 ]; then
    flags+=(--models "$@")
  fi
  if [ "$AUTO_PUSH" = "1" ]; then
    flags+=(--git-push)
  else
    flags+=(--no-git-push)
  fi
  if [ -n "$GIT_BRANCH" ]; then
    flags+=(--git-branch "$GIT_BRANCH")
  fi
  "$PYTHON_BIN" scripts/sync_results.py "${flags[@]}" || echo "[WARN] Non-fatal checkpoint sync warning (${label})"
}

COMMON_GPU_FLAGS=(--out-dir "$OUT_DIR" --shards "$SHARDS")
if [ -n "$GPU_IDS" ]; then
  COMMON_GPU_FLAGS+=(--gpu-ids "$GPU_IDS")
fi
if [ "$OFFLINE" = "1" ]; then
  COMMON_GPU_FLAGS+=(--offline)
fi
if [ "$IS_MOCK" = "1" ]; then
  COMMON_GPU_FLAGS+=(--mock)
  R6_SEEDS="42"
  LATENCY_LIMIT="6"
fi

to_upper() {
  printf '%s' "$1" | tr '[:lower:]' '[:upper:]'
}

should_run() {
  local want_u
  want_u="$(to_upper "$1")"
  if [ "$(to_upper "$PART")" = "ALL" ]; then
    return 0
  fi
  IFS=',' read -ra PARTS <<< "$PART"
  for p in "${PARTS[@]}"; do
    if [ "$(to_upper "$p")" = "$want_u" ]; then
      return 0
    fi
  done
  return 1
}

# Pre-step: unpack compressed repo caches if running live against outputs/
if [ "$IS_MOCK" = "0" ]; then
  banner "Pre-step: Unpacking compressed JSONL caches into $OUT_DIR"
  "$PYTHON_BIN" scripts/sync_results.py --mode unpack --repo-dir . --out-dir "$OUT_DIR" || true
else
  banner "Mock Pre-step: Seeding synthetic minimal caches for 3 anchor models + Nemotron"
  for M_MOCK in "Qwen/Qwen3.5-4B" "Qwen/Qwen3-4B" "HuggingFaceTB/SmolLM3-3B"; do
    "$PYTHON_BIN" scripts/run_matrix.py \
      --model "$M_MOCK" --mock --out-dir "$OUT_DIR" --data-dir "$DATA_DIR" \
      --strict-diag >/dev/null
  done
fi

# ------------------------------------------------------------------------------
# Track E: Upgraded M2-ZeroTok, dev_60-calibrated M2_Adapt_State, & Live E2E Latency
# (Runs first so m2_b512 is ready for Track C/D PromptRep composition on every model.)
# ------------------------------------------------------------------------------
if should_run "E"; then
  banner "Track E: Upgraded M2-ZeroTok + dev_60-calibrated M2_Adapt_State + Live E2E Latency"
  if [ "$IS_MOCK" = "1" ]; then
    E_MODELS=("Qwen/Qwen3.5-4B" "Qwen/Qwen3-4B" "HuggingFaceTB/SmolLM3-3B")
  else
    E_MODELS=(
      "Qwen/Qwen3.5-0.8B"
      "Qwen/Qwen3.5-2B"
      "Qwen/Qwen3.5-4B"
      "Qwen/Qwen3.5-9B"
      "Qwen/Qwen3-4B"
      "HuggingFaceTB/SmolLM3-3B"
    )
  fi
  for M_E in "${E_MODELS[@]}"; do
    echo "[spotlight-v${REPO_VERSION}] Track E -> ${M_E}"
    EXTRA_LAT=()
    if [[ "$M_E" == "Qwen/Qwen3.5-4B" || "$M_E" == "Qwen/Qwen3-4B" || "$M_E" == "HuggingFaceTB/SmolLM3-3B" ]]; then
      if [ "$IS_MOCK" = "0" ] && [ "$REFRESH_LATENCY" = "1" ]; then
        E_DIR="$OUT_DIR/$(slug_of "$M_E")"
        rm -f "$E_DIR/ext_zerotok_latency_cache.jsonl" "$E_DIR/ext_zerotok_latency_cache.jsonl.gz"
      fi
      EXTRA_LAT=(--benchmark-latency --latency-limit "$LATENCY_LIMIT")
    fi
    "$PYTHON_BIN" scripts/ext_m2_state_and_adaptive.py \
      --model "$M_E" \
      --workers-per-gpu "$WORKERS_PER_GPU" \
      --upgrade-v07 \
      "${EXTRA_LAT[@]}" \
      "${COMMON_GPU_FLAGS[@]}"
  done
  checkpoint_sync "spotlight-v07-track-E-state-adapt" "${E_MODELS[@]}"
fi

# ------------------------------------------------------------------------------
# Track C: Symmetric 3-Anchor Matrix (SmolLM3-3B ext baselines; Qwen3-4B OOD/MATH)
# ------------------------------------------------------------------------------
if should_run "C"; then
  banner "Track C: Symmetric 3-Anchor Matrix (SmolLM3-3B ext baselines; Qwen3-4B IFBench & MATH-500)"

  "$PYTHON_BIN" scripts/ext_external_baselines.py \
    --model "HuggingFaceTB/SmolLM3-3B" \
    --workers-per-gpu "$WORKERS_PER_GPU" \
    --with-composition \
    "${COMMON_GPU_FLAGS[@]}"

  "$PYTHON_BIN" scripts/ext_ifbench_ood.py \
    --model "Qwen/Qwen3-4B" \
    --workers-per-gpu "$WORKERS_PER_GPU" \
    "${COMMON_GPU_FLAGS[@]}"

  "$PYTHON_BIN" scripts/ext_math500_eval.py \
    --model "Qwen/Qwen3-4B" \
    --workers-per-gpu "$WORKERS_PER_GPU" \
    "${COMMON_GPU_FLAGS[@]}"

  checkpoint_sync "spotlight-v07-track-C-symmetry" "HuggingFaceTB/SmolLM3-3B" "Qwen/Qwen3-4B"
fi

# ------------------------------------------------------------------------------
# Track D: Empirical C-BARR + PromptRep(B=0) Composability
# ------------------------------------------------------------------------------
if should_run "D"; then
  banner "Track D: Empirical C-BARR + PromptRep(B=0) Composition (Qwen3.5-4B, Qwen3-4B)"
  for M_D in "Qwen/Qwen3.5-4B" "Qwen/Qwen3-4B"; do
    "$PYTHON_BIN" scripts/ext_external_baselines.py \
      --model "$M_D" \
      --workers-per-gpu "$WORKERS_PER_GPU" \
      --with-composition \
      "${COMMON_GPU_FLAGS[@]}"
  done
  checkpoint_sync "spotlight-v07-track-D-promptrep-comp" "Qwen/Qwen3.5-4B" "Qwen/Qwen3-4B"
fi

# ------------------------------------------------------------------------------
# Track F: Real Verified LLM-Paraphrased IFEval Stress Test
# ------------------------------------------------------------------------------
if should_run "F"; then
  banner "Track F: Verified LLM-Paraphrased IFEval Stress Test (Paraphraser: $PARAPHRASE_MODEL)"
  for M_F in "Qwen/Qwen3.5-4B" "Qwen/Qwen3-4B" "HuggingFaceTB/SmolLM3-3B"; do
    F_ARGS=(
      --model "$M_F"
      --out-dir "$OUT_DIR"
      --llm-paraphrase
      --llm-paraphrase-model "$PARAPHRASE_MODEL"
      --shards "$SHARDS"
      --workers-per-gpu "$WORKERS_PER_GPU"
    )
    if [ -n "$GPU_IDS" ]; then
      F_ARGS+=(--gpu-ids "$GPU_IDS")
    fi
    if [ "$IS_MOCK" = "1" ]; then
      F_ARGS+=(--mock)
    fi
    "$PYTHON_BIN" scripts/ext_prefill_mlp.py "${F_ARGS[@]}"
  done
  checkpoint_sync "spotlight-v07-track-F-llm-para" "Qwen/Qwen3.5-4B" "Qwen/Qwen3-4B" "HuggingFaceTB/SmolLM3-3B"
fi

# ------------------------------------------------------------------------------
# Track B: Fixed Pre-Warper Entropy + Dense KV-Evicted 3-Seed T=0.6 Sweep
# ------------------------------------------------------------------------------
if should_run "B"; then
  banner "Track B: Fixed Pre-Warper Shannon Entropy & Dense KV-Evicted 3-Seed T=0.6 Validation"

  check_stale_r6_entropy() {
    local eval_p="$1"
    "$PYTHON_BIN" - "$eval_p" <<'PY'
import gzip, json, math, pathlib, sys
p = pathlib.Path(sys.argv[1])
gz = pathlib.Path(str(p) + ".gz")
if p.is_file():
    lines = p.read_text(encoding="utf-8").splitlines()
elif gz.is_file():
    with gzip.open(gz, "rt", encoding="utf-8") as fh:
        lines = fh.read().splitlines()
else:
    sys.exit(1)  # no cache yet
vals = []
for ln in lines:
    if not ln.strip():
        continue
    r = json.loads(ln)
    pr = r.get("probe") or {}
    hm = pr.get("H_max")
    if hm is not None:
        vals.append(float(hm))
# Stale pre-v0.7 top_p cache has NaN H_max (or all 0.0 from NaN sanitizer)
has_non_finite = any(not math.isfinite(x) for x in vals)
all_zero = bool(vals) and all(math.isfinite(x) and abs(x) < 1e-9 for x in vals)
sys.exit(0 if (has_non_finite or all_zero) else 1)
PY
  }

  for M_B in "Qwen/Qwen3.5-4B" "HuggingFaceTB/SmolLM3-3B"; do
    SLUG_B="$(slug_of "$M_B")"
    for SEED_B in $R6_SEEDS; do
      R6_SLUG="${SLUG_B}__T0.6_tp0.95_pp1.5_s${SEED_B}"
      R6_DIR="$OUT_DIR/$R6_SLUG"

      if [ "$IS_MOCK" = "0" ] && [ -d "$R6_DIR" ]; then
        NEED_WIPE=0
        if [ "$REFRESH_R6" = "on" ]; then
          NEED_WIPE=1
        elif [ "$REFRESH_R6" = "auto" ] && check_stale_r6_entropy "$R6_DIR/eval_450_cache.jsonl"; then
          NEED_WIPE=1
        fi
        if [ "$NEED_WIPE" = "1" ]; then
          echo "[Track B] Refreshing stale pre-v0.7 NaN/zero-entropy R6 caches in $R6_DIR"
          rm -rf "$R6_DIR/shards"
          rm -f "$R6_DIR/seed_60_cache.jsonl" "$R6_DIR/seed_60_cache.jsonl.gz" \
                "$R6_DIR/dev_60_cache.jsonl" "$R6_DIR/dev_60_cache.jsonl.gz" \
                "$R6_DIR/eval_450_cache.jsonl" "$R6_DIR/eval_450_cache.jsonl.gz" \
                "$R6_DIR/calibration_summary.json" \
                "$R6_DIR/ext_m2_state_adaptive_cache.jsonl" "$R6_DIR/ext_m2_state_adaptive_cache.jsonl.gz" \
                "$R6_DIR/ext_dev60_state_cache.jsonl" "$R6_DIR/ext_dev60_state_cache.jsonl.gz" \
                "$R6_DIR/matrix_summary.json" "$R6_DIR/matrix_summary_strict341.json" \
                "$R6_DIR/ext_m2_state_adaptive.json"
        fi
      fi

      if [ "$IS_MOCK" = "1" ]; then
        "$PYTHON_BIN" scripts/run_matrix.py \
          --model "$M_B" --mock --out-dir "$OUT_DIR" --data-dir "$DATA_DIR" \
          --temperature 0.6 --top-p 0.95 --presence-penalty 1.5 --seed "$SEED_B" \
          --strict-diag >/dev/null
      else
        R6_GPU_ARGS=(
          --part r6
          --r6-models "$M_B"
          --r6-seeds "$SEED_B"
          --shards "$SHARDS"
          --workers-per-gpu "$WORKERS_PER_GPU"
          --out-dir "$OUT_DIR"
          --data-dir "$DATA_DIR"
          --no-unpack
          --skip-smoke
          --skip-preflight
          --no-push
        )
        [ "$WORKERS_PER_GPU" = "max" ] && R6_GPU_ARGS+=(--gpu-boost)
        [ -n "$GPU_IDS" ] && R6_GPU_ARGS+=(--gpu "$GPU_IDS")
        [ -n "${HF_HOME:-}" ] && R6_GPU_ARGS+=(--hf-home "$HF_HOME")
        [ "$OFFLINE" = "1" ] && R6_GPU_ARGS+=(--offline)
        bash scripts/run_gpu_phases_4_to_6.sh "${R6_GPU_ARGS[@]}"
      fi

      # Run upgraded M2_Adapt_State on sampled directory (with dense 36L KV eviction enabled on SmolLM3-3B!)
      ST_SAMP_FLAGS=(--upgrade-v07)
      if [[ "$M_B" == *"SmolLM3"* ]]; then
        ST_SAMP_FLAGS+=(--allow-sampled-state-surgery)
      fi
      "$PYTHON_BIN" scripts/ext_m2_state_and_adaptive.py \
        --model "$M_B" \
        --model-slug "$R6_SLUG" \
        --workers-per-gpu "$WORKERS_PER_GPU" \
        --seed "$SEED_B" \
        "${ST_SAMP_FLAGS[@]}" \
        "${COMMON_GPU_FLAGS[@]}"

      checkpoint_sync "spotlight-v07-track-B-${R6_SLUG}" "$R6_SLUG"
    done
  done
fi

# ------------------------------------------------------------------------------
# Track A: 2nd Hybrid Linear-Attention / SSM Family (NVIDIA-Nemotron-Nano-9B-v2)
# ------------------------------------------------------------------------------
if should_run "A"; then
  banner "Track A: 2nd Hybrid SSM Family ($NEMOTRON_MODEL — Mamba-2 + Attention)"
  NEM_SLUG="$(slug_of "$NEMOTRON_MODEL")"

  if [ "$IS_MOCK" = "0" ] && [ "$INSTALL_MAMBA_SSM" = "1" ]; then
    echo "[Track A] Checking optional mamba-ssm fast kernel (non-fatal; transformers 5.x has PyTorch fallback)..."
    "$PYTHON_BIN" -c "import mamba_ssm" 2>/dev/null || "$PYTHON_BIN" -m pip install --no-build-isolation mamba-ssm || true
  fi

  if [ "$IS_MOCK" = "1" ]; then
    "$PYTHON_BIN" scripts/run_matrix.py \
      --model "$NEMOTRON_MODEL" --mock --out-dir "$OUT_DIR" --data-dir "$DATA_DIR" \
      --strict-diag >/dev/null
  else
    A_GPU_ARGS=(
      --part all
      --models "$NEMOTRON_MODEL"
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
    [ "$WORKERS_PER_GPU" = "max" ] && A_GPU_ARGS+=(--gpu-boost)
    [ -n "$GPU_IDS" ] && A_GPU_ARGS+=(--gpu "$GPU_IDS")
    [ -n "${HF_HOME:-}" ] && A_GPU_ARGS+=(--hf-home "$HF_HOME")
    [ "$OFFLINE" = "1" ] && A_GPU_ARGS+=(--offline)
    bash scripts/run_gpu_phases_4_to_6.sh "${A_GPU_ARGS[@]}"
  fi
  checkpoint_sync "spotlight-v07-track-A-matrix-${NEM_SLUG}" "$NEMOTRON_MODEL"

  # Mamba-2 SSM state blending (recurrent-only & joint recurrent+conv+KV eviction) on E_hurt
  BLEND_ARGS=(--model "$NEMOTRON_MODEL" --out-dir "$OUT_DIR" --alphas 0.0 0.25 0.5 0.75 1.0 --shards "$SHARDS")
  if [ -n "$GPU_IDS" ]; then
    BLEND_ARGS+=(--gpu-ids "$GPU_IDS")
  fi
  if [ "$IS_MOCK" = "1" ]; then
    BLEND_ARGS+=(--mock)
  fi
  "$PYTHON_BIN" scripts/ext_deltanet_blend.py "${BLEND_ARGS[@]}"
  "$PYTHON_BIN" scripts/ext_deltanet_blend.py "${BLEND_ARGS[@]}" \
    --blend-conv-state --evict-think-kv \
    --out-json "$OUT_DIR/$NEM_SLUG/ext_deltanet_blend_conv_kv.json"

  # End-to-end M2-ZeroTok (Mamba-2 SSM), M2-Adapt, & live E2E latency
  "$PYTHON_BIN" scripts/ext_m2_state_and_adaptive.py \
    --model "$NEMOTRON_MODEL" \
    --workers-per-gpu "$WORKERS_PER_GPU" \
    --upgrade-v07 \
    --benchmark-latency \
    --latency-limit "$LATENCY_LIMIT" \
    "${COMMON_GPU_FLAGS[@]}"

  # Published external baselines + PromptRep(B=0) composition
  "$PYTHON_BIN" scripts/ext_external_baselines.py \
    --model "$NEMOTRON_MODEL" \
    --workers-per-gpu "$WORKERS_PER_GPU" \
    --with-composition \
    "${COMMON_GPU_FLAGS[@]}"

  # Zero-shot OOD IFBench & competition MATH-500
  "$PYTHON_BIN" scripts/ext_ifbench_ood.py \
    --model "$NEMOTRON_MODEL" \
    --workers-per-gpu "$WORKERS_PER_GPU" \
    "${COMMON_GPU_FLAGS[@]}"

  "$PYTHON_BIN" scripts/ext_math500_eval.py \
    --model "$NEMOTRON_MODEL" \
    --workers-per-gpu "$WORKERS_PER_GPU" \
    "${COMMON_GPU_FLAGS[@]}"

  # Prefill MLP + LLM-paraphrased stress test
  F_NEM=(--model "$NEMOTRON_MODEL" --out-dir "$OUT_DIR" --llm-paraphrase --llm-paraphrase-model "$PARAPHRASE_MODEL" --shards "$SHARDS" --workers-per-gpu "$WORKERS_PER_GPU")
  if [ -n "$GPU_IDS" ]; then
    F_NEM+=(--gpu-ids "$GPU_IDS")
  fi
  if [ "$IS_MOCK" = "1" ]; then
    F_NEM+=(--mock)
  fi
  "$PYTHON_BIN" scripts/ext_prefill_mlp.py "${F_NEM[@]}"

  checkpoint_sync "spotlight-v07-track-A-complete-${NEM_SLUG}" "$NEMOTRON_MODEL"
fi

# ------------------------------------------------------------------------------
# Final Analysis, Anonymity Audit, Packing, and Optional Git Commit/Push
# ------------------------------------------------------------------------------
if should_run "analyze"; then
  banner "Final Phase 7 Analysis, Anonymity Check & Artifact Sync"
  N_BOOT_ARG=10000
  if [ "$IS_MOCK" = "1" ]; then
    N_BOOT_ARG=200
    FIG_DIR="$OUT_DIR/figs"
    TABLE_DIR="$OUT_DIR/tables"
  fi
  "$PYTHON_BIN" scripts/analyze_and_plot.py \
    --out-dir "$OUT_DIR" \
    --fig-dir "$FIG_DIR" \
    --table-dir "$TABLE_DIR" \
    --n-boot "$N_BOOT_ARG"

  if [ "$IS_MOCK" = "0" ]; then
    bash scripts/check_anonymity.sh
    if [ "$AUTO_COMMIT" = "1" ]; then
      FINAL_FLAGS=(--mode push --repo-dir . --out-dir "$OUT_DIR" --label "spotlight-v07-complete")
      if [ "$AUTO_PUSH" = "1" ]; then
        FINAL_FLAGS+=(--git-push --strict)
      else
        FINAL_FLAGS+=(--no-git-push)
      fi
      if [ -n "$GIT_BRANCH" ]; then
        FINAL_FLAGS+=(--git-branch "$GIT_BRANCH")
      fi
      "$PYTHON_BIN" scripts/sync_results.py "${FINAL_FLAGS[@]}"
    else
      "$PYTHON_BIN" scripts/sync_results.py --mode pack --repo-dir . --out-dir "$OUT_DIR"
    fi
  fi
fi

banner "C-BARR v0.7.1 Spotlight Suite COMPLETE (part=$PART, mock=$IS_MOCK)"
