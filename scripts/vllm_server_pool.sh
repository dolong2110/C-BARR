#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# C-BARR Multi-Replica vLLM / SGLang Server Pool Launcher
# ==============================================================================
# Launches N tensor-parallel (TP) vLLM or SGLang OpenAI-compatible replicas
# across all available GPUs (e.g., 4 x TP=2 replicas for Qwen4-35B-A3B-FP8 on
# 8x L40, or 8 x TP=1 replicas for <=14B models) with prefix caching + CUDA
# graphs + continuous batching, waits for /health 200 OK, and writes
# CBARR_VLLM_URLS + CBARR_VLLM_PIDS to --state-file for clean teardown.
#
# Usage:
#   bash scripts/vllm_server_pool.sh start \
#     --model Qwen/Qwen4-35B-A3B-FP8 --gpus 0,1,2,3,4,5,6,7 --tp auto \
#     --port-base 8100 --state-file /tmp/cbarr_vllm_pool.env
#   bash scripts/vllm_server_pool.sh stop --state-file /tmp/cbarr_vllm_pool.env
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

ACTION="${1:-}"
if [ "$ACTION" != "start" ] && [ "$ACTION" != "stop" ] && [ "$ACTION" != "plan" ]; then
  echo "Usage: $0 <start|stop|plan> [--model ID] [--gpus 0,1,...] [--tp auto|1|2|4] [--engine vllm|sglang] [--port-base 8100] [--state-file PATH]" >&2
  exit 2
fi
shift

MODEL_ID=""
GPU_IDS=""
TP_ARG="auto"
ENGINE="vllm"
PORT_BASE=8100
STATE_FILE="/tmp/cbarr_vllm_pool.env"
LOG_DIR="outputs/logs/vllm_pool"
MAX_MODEL_LEN=8192
MAX_NUM_SEQS=64
GPU_MEM_UTIL="0.90"
ENABLE_MTP=0
WAIT_TIMEOUT=600
EXTRA_SERVER_ARGS=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model) MODEL_ID="$2"; shift 2 ;;
    --gpus|--gpu|--gpu-ids) GPU_IDS="$2"; shift 2 ;;
    --tp|--tensor-parallel-size) TP_ARG="$2"; shift 2 ;;
    --engine) ENGINE="$2"; shift 2 ;;
    --port-base) PORT_BASE="$2"; shift 2 ;;
    --state-file) STATE_FILE="$2"; shift 2 ;;
    --log-dir) LOG_DIR="$2"; shift 2 ;;
    --max-model-len) MAX_MODEL_LEN="$2"; shift 2 ;;
    --max-num-seqs) MAX_NUM_SEQS="$2"; shift 2 ;;
    --gpu-mem-util) GPU_MEM_UTIL="$2"; shift 2 ;;
    --mtp|--enable-mtp) ENABLE_MTP=1; shift ;;
    --wait-timeout) WAIT_TIMEOUT="$2"; shift 2 ;;
    --extra-args) EXTRA_SERVER_ARGS="$2"; shift 2 ;;
    *) echo "Unknown flag: $1" >&2; exit 2 ;;
  esac
done

stop_pool() {
  if [ ! -f "$STATE_FILE" ]; then
    return 0
  fi
  # shellcheck disable=SC1090
  source "$STATE_FILE" || true
  local pids="${CBARR_VLLM_PIDS:-}"
  if [ -n "$pids" ]; then
    echo "[vllm_pool] Stopping replicas (PIDs: $pids)..."
    for p in $pids; do
      kill -TERM "$p" 2>/dev/null || true
    done
    sleep 3
    for p in $pids; do
      if kill -0 "$p" 2>/dev/null; then
        kill -KILL "$p" 2>/dev/null || true
      fi
    done
    sleep 2
  fi
  rm -f "$STATE_FILE"
  echo "[vllm_pool] Stopped cleanly."
}

if [ "$ACTION" = "stop" ]; then
  stop_pool
  exit 0
fi

if [ -z "$MODEL_ID" ]; then
  echo "[vllm_pool] ERROR: --model is required for '$ACTION'." >&2
  exit 2
fi

# Plan optimal TP size and GPU slices using Python + live nvidia-smi (or mock fallback in plan mode)
PLAN_OUT="$("$PYTHON_BIN" - "$MODEL_ID" "$GPU_IDS" "$TP_ARG" "$GPU_MEM_UTIL" <<'PY'
import json, math, os, subprocess, sys

model_id = sys.argv[1]
gpu_arg = sys.argv[2].strip()
tp_arg = sys.argv[3].strip().lower()
req_util = float(sys.argv[4])

def detect_gpus():
    explicit = bool(gpu_arg)
    if gpu_arg:
        ids = [g.strip() for g in gpu_arg.split(",") if g.strip()]
    else:
        vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
        if vis:
            ids = [g.strip() for g in vis.split(",") if g.strip()]
        else:
            ids = []
    vram_by_id = {}
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.total,memory.free", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        )
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 3:
                vram_by_id[parts[0]] = (float(parts[1]) / 1024.0, float(parts[2]) / 1024.0)
        if not ids:
            ids = sorted(vram_by_id.keys(), key=lambda x: int(x) if x.isdigit() else 999)
    except Exception:
        if not ids:
            ids = ["0"]

    # On shared multi-user GPU servers, automatically skip heavily occupied GPUs when --gpus was not pinned
    if vram_by_id and not explicit:
        # Prefer GPUs with >= 80% free VRAM (sorted by most free VRAM first, then GPU index)
        healthy = [
            i for i in ids
            if i in vram_by_id and vram_by_id[i][1] >= max(10.0, 0.80 * vram_by_id[i][0])
        ]
        if healthy:
            ids = sorted(
                healthy,
                key=lambda i: (-round(vram_by_id[i][1], 1), int(i) if i.isdigit() else 999),
            )
        else:
            ids = sorted(
                ids,
                key=lambda i: (-round(vram_by_id.get(i, (45.0, 45.0))[1], 1), int(i) if i.isdigit() else 999),
            )

    min_free = min((vram_by_id[i][1] for i in ids if i in vram_by_id), default=45.0)
    min_total = min((vram_by_id[i][0] for i in ids if i in vram_by_id), default=45.0)
    return ids, min_total, min_free, vram_by_id

ids, min_vram_gb, min_free_gb, vram_by_id = detect_gpus()
n_gpus = len(ids)

ml = model_id.lower()
is_q4 = "qwen4" in ml
is_fp8 = "fp8" in ml

# Required GPU VRAM for model weights + KV cache headroom under vLLM TP
if is_q4 and is_fp8:
    need_gb = 64.0
elif is_q4:
    need_gb = 128.0
elif "70b" in ml or "72b" in ml:
    need_gb = 78.0 if is_fp8 else 150.0
elif "32b" in ml or "35b" in ml or "30b" in ml:
    need_gb = 42.0 if is_fp8 else 72.0
elif "14b" in ml:
    need_gb = 32.0
else:
    need_gb = 22.0

if tp_arg != "auto":
    tp = max(1, int(tp_arg))
else:
    usable_per_gpu = max(8.0, min(min_vram_gb * 0.88, min_free_gb * 0.92))
    raw_tp = max(1, int(math.ceil(need_gb / usable_per_gpu)))
    # Round up to power of 2 (1, 2, 4, 8) for clean attention-head / TP sharding
    tp = 1
    while tp < raw_tp and tp * 2 <= n_gpus:
        tp *= 2
    tp = min(tp, n_gpus)

groups = []
group_utils = []
for i in range(0, len(ids) - tp + 1, tp):
    grp = ids[i : i + tp]
    groups.append(",".join(grp))
    if vram_by_id:
        min_frac = min(vram_by_id[g][1] / max(1.0, vram_by_id[g][0]) for g in grp if g in vram_by_id)
        safe_u = min(req_util, max(0.70, round(min_frac - 0.05, 2)))
    else:
        safe_u = req_util
    group_utils.append(f"{safe_u:.2f}")
if not groups:
    groups = [",".join(ids)]
    group_utils = [f"{req_util:.2f}"]
    tp = len(ids)

print(json.dumps({
    "tp": tp,
    "groups": groups,
    "group_utils": group_utils,
    "min_vram_gb": round(min_vram_gb, 1),
    "min_free_gb": round(min_free_gb, 1),
    "need_gb": need_gb,
}))
PY
)"

if [ "$ACTION" = "plan" ]; then
  echo "$PLAN_OUT"
  exit 0
fi

TP_SIZE="$("$PYTHON_BIN" -c "import json,sys; print(json.loads(sys.argv[1])['tp'])" "$PLAN_OUT")"
GROUPS_LINES="$("$PYTHON_BIN" -c "import json,sys; d=json.loads(sys.argv[1]); print('\n'.join(f'{g}|{u}' for g,u in zip(d['groups'], d['group_utils'])))" "$PLAN_OUT")"

mkdir -p "$LOG_DIR"
stop_pool
rm -f "$LOG_DIR"/replica_*.log

PIDS=()
URLS=()
REPLICA_IDX=0

MODEL_LC="$(echo "$MODEL_ID" | tr '[:upper:]' '[:lower:]')"
NEED_TRUST_RC=0
if [[ "$MODEL_LC" == *"qwen4"* ]] || [[ "$MODEL_LC" == *"nemotron"* ]]; then
  NEED_TRUST_RC=1
fi

echo "[vllm_pool] Starting $ENGINE pool for $MODEL_ID (TP=$TP_SIZE, max_len=$MAX_MODEL_LEN, max_seqs=$MAX_NUM_SEQS)"

while IFS='|' read -r gpu_grp grp_util; do
  [ -z "$gpu_grp" ] && continue
  eff_util="${grp_util:-$GPU_MEM_UTIL}"
  PORT=$((PORT_BASE + REPLICA_IDX))
  LOG_FILE="$LOG_DIR/replica_${REPLICA_IDX}_port${PORT}.log"
  URLS+=("http://127.0.0.1:${PORT}")

  if [ "$ENGINE" = "sglang" ]; then
    CMD=(
      "$PYTHON_BIN" -m sglang.launch_server
      --model-path "$MODEL_ID"
      --host 127.0.0.1
      --port "$PORT"
      --tp "$TP_SIZE"
      --context-length "$MAX_MODEL_LEN"
      --mem-fraction-static "$eff_util"
    )
    [ "$NEED_TRUST_RC" -eq 1 ] && CMD+=(--trust-remote-code)
  else
    CMD=(
      "$PYTHON_BIN" -m vllm.entrypoints.openai.api_server
      --model "$MODEL_ID"
      --host 127.0.0.1
      --port "$PORT"
      --tensor-parallel-size "$TP_SIZE"
      --max-model-len "$MAX_MODEL_LEN"
      --max-num-seqs "$MAX_NUM_SEQS"
      --gpu-memory-utilization "$eff_util"
      --enable-prefix-caching
    )
    [ "$NEED_TRUST_RC" -eq 1 ] && CMD+=(--trust-remote-code)
    if [[ "$MODEL_LC" == *"qwen4"* ]] || [[ "$MODEL_LC" == *"qwen3.5"* ]] || [[ "$MODEL_LC" == *"vl"* ]]; then
      CMD+=(--language-model-only)
    fi
    if [ "$ENABLE_MTP" -eq 1 ] && [[ "$MODEL_LC" == *"qwen4"* ]]; then
      CMD+=(--speculative-config '{"method":"mtp","num_speculative_tokens":3}')
    fi
  fi

  if [ -n "$EXTRA_SERVER_ARGS" ]; then
    # shellcheck disable=SC2206
    EXTRA_ARR=($EXTRA_SERVER_ARGS)
    CMD+=("${EXTRA_ARR[@]}")
  fi

  echo "[vllm_pool] Launching replica #$REPLICA_IDX on GPUs [$gpu_grp] (util=$eff_util) -> http://127.0.0.1:${PORT} (log: $LOG_FILE)"
  CUDA_VISIBLE_DEVICES="$gpu_grp" VLLM_WORKER_MULTIPROC_METHOD=spawn "${CMD[@]}" >"$LOG_FILE" 2>&1 &
  PIDS+=("$!")
  REPLICA_IDX=$((REPLICA_IDX + 1))
  sleep 1
done <<< "$GROUPS_LINES"

URLS_CSV="$(IFS=,; echo "${URLS[*]}")"
PIDS_STR="${PIDS[*]}"

cat > "$STATE_FILE" <<EOF
export CBARR_VLLM_URLS="${URLS_CSV}"
export CBARR_VLLM_PIDS="${PIDS_STR}"
export CBARR_VLLM_ENGINE="${ENGINE}"
export CBARR_VLLM_MODEL="${MODEL_ID}"
EOF

echo "[vllm_pool] Waiting up to ${WAIT_TIMEOUT}s for ${#URLS[@]} replica(s) to become healthy..."
if ! "$PYTHON_BIN" - "$URLS_CSV" "$WAIT_TIMEOUT" "$PIDS_STR" <<'PY'
import os, sys, time, urllib.request

_direct_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
urls = [u.strip() for u in sys.argv[1].split(",") if u.strip()]
timeout = float(sys.argv[2])
pids = [int(p) for p in sys.argv[3].split() if p.strip()]
deadline = time.monotonic() + timeout
ready = set()
t0 = time.monotonic()
last_log = 0.0

while len(ready) < len(urls) and time.monotonic() < deadline:
    for idx, pid in enumerate(pids):
        try:
            os.kill(pid, 0)
        except OSError:
            print(f"[vllm_pool] ERROR: Replica #{idx} (PID {pid}) exited prematurely!", file=sys.stderr, flush=True)
            sys.exit(1)
    for u in urls:
        if u in ready:
            continue
        for path in ("/health", "/v1/models"):
            try:
                with _direct_opener.open(f"{u}{path}", timeout=3.0) as resp:
                    if 200 <= int(resp.status) < 300:
                        ready.add(u)
                        print(f"[vllm_pool] READY: {u} ({time.monotonic() - t0:.0f}s)", flush=True)
                        break
            except Exception:
                pass
    now = time.monotonic()
    if len(ready) < len(urls) and now - last_log >= 15.0:
        print(f"[vllm_pool] Waiting... {len(ready)}/{len(urls)} replicas ready ({now - t0:.0f}s)", flush=True)
        last_log = now
    if len(ready) < len(urls):
        time.sleep(2.0)

if len(ready) < len(urls):
    missing = [u for u in urls if u not in ready]
    print(f"[vllm_pool] ERROR: Timed out after {timeout:.0f}s; not ready: {missing}", file=sys.stderr, flush=True)
    sys.exit(1)
PY
then
  echo "[vllm_pool] Server startup failed! Tail of replica logs:" >&2
  for lf in "$LOG_DIR"/replica_*.log; do
    [ -f "$lf" ] && echo "--- $lf ---" >&2 && tail -n 25 "$lf" >&2
  done
  stop_pool
  exit 1
fi

echo "[vllm_pool] ALL ${#URLS[@]} REPLICAS READY: CBARR_VLLM_URLS=${URLS_CSV}"
