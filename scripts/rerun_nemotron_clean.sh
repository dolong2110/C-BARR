#!/usr/bin/env bash
set -euo pipefail

# Clean 8-GPU re-run of ONLY nvidia/NVIDIA-Nemotron-Nano-9B-v2 after fixing:
#   1. <SPECIAL_12> EOS stripping across all matrix/baseline/OOD caches, and
#   2. add_special_tokens=False BOS parity with tokenizer_config.json & ext_deltanet_blend.py.
#
# Leaves all other 7 model directories untouched.
#
# Usage on maplecg-laozi (8x NVIDIA L40):
#   CBARR_COLOR=1 bash scripts/rerun_nemotron_clean.sh --gpu-boost --push

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

NEM_MODEL="nvidia/NVIDIA-Nemotron-Nano-9B-v2"
NEM_SLUG="nvidia__NVIDIA-Nemotron-Nano-9B-v2"
OUT_DIR="outputs"
FORWARD_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --out-dir)
      OUT_DIR="$2"
      FORWARD_ARGS+=("$1" "$2")
      shift 2
      ;;
    *)
      FORWARD_ARGS+=("$1")
      shift
      ;;
  esac
done

NEM_DIR="${OUT_DIR}/${NEM_SLUG}"
echo "================================================================================"
echo ">>> [Nemotron Clean Re-Run] Wiping stale caches in ${NEM_DIR} ONLY"
echo "================================================================================"
rm -rf "${NEM_DIR}"

# Run Track A (Matrix strict341+diag491, Mamba-2 blend + Conv+KV, M2-ZeroTok/Adapt + latency,
# External Baselines + PromptRep comp, IFBench, MATH-500, Prefill MLP + LLM paraphrase, & git push).
bash scripts/run_gpu_spotlight_v07.sh \
  --part A \
  --nemotron-model "${NEM_MODEL}" \
  "${FORWARD_ARGS[@]}"

# Post-run hygiene verification: assert zero unstripped <SPECIAL_12> tokens remain in Nemotron outputs.
PYTHON_BIN="${PYTHON_BIN:-$(command -v python3 || command -v python)}"
"$PYTHON_BIN" - "${NEM_DIR}" <<'PY'
import gzip, json, pathlib, sys
nem_dir = pathlib.Path(sys.argv[1])
leaks = {}
for name in ("eval_450_cache.jsonl", "ext_external_baselines_cache.jsonl", "ext_ifbench_ood_cache.jsonl", "ext_math500_cache.jsonl"):
    p = nem_dir / name
    gz = nem_dir / (name + ".gz")
    if p.is_file():
        lines = p.read_text(encoding="utf-8").splitlines()
    elif gz.is_file():
        with gzip.open(gz, "rt", encoding="utf-8") as fh:
            lines = fh.read().splitlines()
    else:
        continue
    bad = 0
    for ln in lines:
        if not ln.strip():
            continue
        r = json.loads(ln)
        for v in r.values():
            if isinstance(v, dict) and "<SPECIAL_" in str(v.get("a_final", "")):
                bad += 1
    if bad:
        leaks[name] = bad
if leaks:
    print(f"[FAIL] Unstripped <SPECIAL_*> tokens still found in {nem_dir}: {leaks}", file=sys.stderr)
    sys.exit(1)
print(f"[OK] Verified 0 unstripped <SPECIAL_*> end tokens across all fresh Nemotron caches in {nem_dir}.")
PY
