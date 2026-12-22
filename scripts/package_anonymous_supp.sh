#!/usr/bin/env bash
set -euo pipefail

# Packages a strictly anonymized NeurIPS supplementary code & artifact ZIP archive.
# Scrubs internal cluster paths, usernames, personal links, and excludes .git/,
# preprint files, raw logs, and uncompressed duplicate JSONL caches.
#
# Usage:
#   bash scripts/package_anonymous_supp.sh [output_zip_path]

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RAW_OUT="${1:-${ROOT_DIR}/dist/cbarr_anonymous_supp.zip}"
case "$RAW_OUT" in
  /*) OUT_ZIP="$RAW_OUT" ;;
  *)  OUT_ZIP="$(pwd)/${RAW_OUT}" ;;
esac
mkdir -p "$(dirname "$OUT_ZIP")"

STAGE_ROOT="$(mktemp -d "${TMPDIR:-/tmp}/cbarr_anon_supp.XXXXXX")"
STAGE_DIR="${STAGE_ROOT}/cbarr_supp"
trap 'rm -rf "$STAGE_ROOT"' EXIT
mkdir -p "$STAGE_DIR"

echo "[pack] Staging anonymized supplementary archive into $STAGE_DIR ..."

# 1. Core metadata & documentation (never bundle .git/, docs/, EXPERIMENT_LOG.md, or preprint files)
for f in VERSION LICENSE requirements.txt pyproject.toml README.md; do
  if [ -f "${ROOT_DIR}/${f}" ]; then
    cp "${ROOT_DIR}/${f}" "${STAGE_DIR}/${f}"
  fi
done

# 2. Source code, scripts, tests, and SHA-256 frozen datasets
for d in src scripts tests data; do
  if [ -d "${ROOT_DIR}/${d}" ]; then
    cp -R "${ROOT_DIR}/${d}" "${STAGE_DIR}/${d}"
  fi
done

# 3. Compressed item-level caches & JSON summaries for fast CPU verification
if [ -d "${ROOT_DIR}/outputs" ]; then
  mkdir -p "${STAGE_DIR}/outputs"
  for f in stats_summary.json cpu_review_audit.json paper_tables.tex PAPER_WRITING_DIGEST.md; do
    if [ -f "${ROOT_DIR}/outputs/${f}" ]; then
      cp "${ROOT_DIR}/outputs/${f}" "${STAGE_DIR}/outputs/${f}"
    fi
  done
  for mdir in "${ROOT_DIR}"/outputs/*; do
    [ -d "$mdir" ] || continue
    base="$(basename "$mdir")"
    case "$base" in
      logs|shards|tmp|__pycache__) continue ;;
    esac
    mkdir -p "${STAGE_DIR}/outputs/${base}"
    find "$mdir" -maxdepth 1 -type f \( -name '*.json' -o -name '*.jsonl.gz' -o -name '*.tex' \) -exec cp {} "${STAGE_DIR}/outputs/${base}/" \;
  done
fi

# 4. Remove caches, OS junk, and any non-anonymous remnants
find "$STAGE_DIR" -name '__pycache__' -type d -exec rm -rf {} + 2>/dev/null || true
find "$STAGE_DIR" -name '*.pyc' -o -name '.DS_Store' -delete 2>/dev/null || true

# 5. Scrub repository-specific usernames, cluster paths, and internal doc links in staged copy
python3 - "$STAGE_DIR" <<'PYEOF'
import pathlib, re, sys

stage = pathlib.Path(sys.argv[1])

# Remove internal Google Doc line from staged README.md
readme = stage / "README.md"
if readme.is_file():
    lines = readme.read_text(encoding="utf-8").splitlines(keepends=True)
    lines = [l for l in lines if "docs.google.com" not in l and "drive.google.com" not in l]
    readme.write_text("".join(lines), encoding="utf-8")

# Anonymize GitHub handle / NFS cluster hints inside staged scripts and README
replacements = [
    (re.compile(r"https?://github\.com/[A-Za-z0-9_.-]+/C-BARR(\.git)?", re.I), "https://anonymous.4open.science/r/C-BARR"),
    (re.compile(r"git@github\.com:[A-Za-z0-9_.-]+/C-BARR(\.git)?", re.I), "https://anonymous.4open.science/r/C-BARR"),
    (re.compile(r"\bdolong2110\b", re.I), "anonymous-author"),
    (re.compile(r"/home/[A-Za-z0-9_.-]+/maplecg_nfs/[^\s\"'`]+", re.I), "${HF_HOME:-/tmp/cbarr_hf_cache}"),
    (re.compile(r"maplecg_nfs", re.I), "shared_nfs"),
    (re.compile(r"maplecg-laozi", re.I), "gpu-node"),
    (re.compile(r"\bmaplecg\b", re.I), "cluster"),
    (re.compile(r"\b(nguyenpk|kakaeriol|longchaudo)\b", re.I), "anon_user"),
]

text_exts = {".py", ".sh", ".md", ".txt", ".json", ".tex", ".toml", ".cfg", ".yml", ".yaml"}
for p in sorted(stage.rglob("*")):
    if not p.is_file() or p.suffix.lower() not in text_exts:
        continue
    if p.name == "package_anonymous_supp.sh":
        continue
    txt = p.read_text(encoding="utf-8", errors="ignore")
    new_txt = txt
    for pat, rep in replacements:
        new_txt = pat.sub(rep, new_txt)
    if new_txt != txt:
        p.write_text(new_txt, encoding="utf-8")

# Strict post-scrub verification gate (fail hard if ANY identifying pattern remains)
forbidden = re.compile(
    r"(longchaudo|Chau\s+Do|Chau\s+Tuan|UT\s+Austin|Paris\s+Dauphine|dolong2110|"
    r"nguyenpk|kakaeriol|maplecg|laozi|docs\.google\.com|drive\.google\.com|"
    r"/Users/[A-Za-z0-9_.-]+|/home/(?!anon_user)[A-Za-z0-9_.-]+)",
    re.I,
)
leaks = []
for p in sorted(stage.rglob("*")):
    if not p.is_file() or p.suffix.lower() not in text_exts:
        continue
    if p.name == "package_anonymous_supp.sh":
        continue
    txt = p.read_text(encoding="utf-8", errors="ignore")
    for m in forbidden.finditer(txt):
        leaks.append((str(p.relative_to(stage)), m.group(0)))

if leaks:
    print("[FAIL] Anonymity leak(s) detected in staged supplementary archive:", file=sys.stderr)
    for rel, tok in leaks[:20]:
        print(f"  - {rel}: {tok!r}", file=sys.stderr)
    sys.exit(1)

print("[pack] Anonymity verification PASSED (0 leaks across staged text files).")
PYEOF

# Remove this packager script's own scrub-pattern literals from the staged archive
rm -f "${STAGE_DIR}/scripts/package_anonymous_supp.sh"

rm -f "$OUT_ZIP"
(cd "$STAGE_ROOT" && zip -rq "$OUT_ZIP" cbarr_supp)
SIZE_H="$(du -h "$OUT_ZIP" | awk '{print $1}')"
echo "[pack] Wrote anonymized supplementary archive: $OUT_ZIP ($SIZE_H)"
