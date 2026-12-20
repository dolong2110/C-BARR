"""End-to-end cached execution matrix for Cascaded Budgeted Adaptive Reasoning Routing (C-BARR).

Handles dataset SHA-256 verification, hardware dtype resolution, Stage-1/Stage-2 deterministic greedy
decode reuse, zero-leakage Gate-2 calibration diagnostics, Section 6 causal controls, and per-step
ledger checkpointing via scripts/log_experiment.py.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import pathlib
import shutil
import subprocess
import sys
import threading
import time
from typing import Any, Callable
import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.versioning import get_version_provenance
from src.engine import CBARRDualModeEngine, run_gate1_lexical
from src.graders import grade_item, has_4gram_repetition_loop, has_cot_spillover
from src.logfmt import banner, hl
from src.vllm_engine import CBARRVLLMEngine, default_vllm_concurrency, parse_vllm_urls
from src.metrics import (
    SLICE_ORDER,
    compute_4regime_and_oracle,
    compute_causal_decomposition,
    compute_conformal_risk_bounds,
    evaluate_system_table,
    exact_and_midp_mcnemar,
    holm_bonferroni,
    wilson_ci,
)
from src.routers import (
    CBARRCalibrator,
    CalibratedRouterParams,
    compute_calibration_diagnostics,
    resolve_all_variants_for_item,
    resolve_m2_prec_variant,
)

REQUIRED_DATA_SPLITS: tuple[str, ...] = (
    "seed_60.jsonl",
    "dev_60.jsonl",
    "eval_450.jsonl",
    "ifeval_diag_491.jsonl",
    "ifeval_diag_341_strict.jsonl",
)


def verify_manifest_integrity(data_dir: pathlib.Path) -> dict[str, str]:
    """Verifies frozen dataset split files against data/manifest_sha256.json."""
    manifest_path = data_dir / "manifest_sha256.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing frozen split manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for fname in REQUIRED_DATA_SPLITS:
        if fname not in manifest:
            raise RuntimeError(f"Manifest {manifest_path} missing required entry: {fname}")
    for fname, expected_sha in manifest.items():
        fpath = data_dir / fname
        if not fpath.exists():
            raise FileNotFoundError(f"Missing frozen split file listed in manifest: {fpath}")
        actual_sha = hashlib.sha256(fpath.read_bytes()).hexdigest()
        if actual_sha != expected_sha:
            raise RuntimeError(
                f"SHA-256 mismatch for {fpath}: expected {expected_sha}, got {actual_sha}. "
                "Do NOT re-run freeze_datasets.py; restore the frozen artifact."
            )
    return manifest


def _mps_supports_bf16() -> bool:
    """Checks whether Apple Silicon MPS supports native bfloat16 matmul cleanly."""
    if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
        return False
    try:
        probe = torch.ones((2, 2), device="mps", dtype=torch.bfloat16)
        _ = float((probe @ probe).sum().item())
        return True
    except Exception:
        return False


def _release_accelerator_cache(device_str: str) -> None:
    """Frees idle allocator blocks on MPS or CUDA during long per-item sweeps."""
    if device_str == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
        torch.mps.empty_cache()
    elif device_str.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()


def resolve_device_and_dtype(
    device_arg: str = "auto", dtype_arg: str = "auto"
) -> tuple[str, torch.dtype]:
    """Resolves target compute device and hardware-appropriate floating dtype (BF16 on sm>=80 & supported MPS)."""
    if device_arg == "auto":
        if torch.cuda.is_available():
            dev = "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            dev = "mps"
        else:
            dev = "cpu"
    else:
        dev = device_arg

    dtype_map = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    if dtype_arg != "auto":
        if dtype_arg not in dtype_map:
            raise ValueError(f"Unsupported --dtype {dtype_arg!r}; choose from auto, bfloat16, float16, float32")
        return dev, dtype_map[dtype_arg]

    if dev.startswith("cuda"):
        dev_idx = int(dev.split(":", 1)[1]) if ":" in dev else 0
        has_native_bf16 = (
            torch.cuda.is_available()
            and torch.cuda.is_bf16_supported()
            and torch.cuda.get_device_capability(dev_idx)[0] >= 8
        )
        return dev, (torch.bfloat16 if has_native_bf16 else torch.float16)
    if dev == "mps":
        return dev, (torch.bfloat16 if _mps_supports_bf16() else torch.float16)
    return dev, torch.float32


def _load_jsonl(path: pathlib.Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


_GRADE_LOCK = threading.Lock()


def _annotate_run(item: dict[str, Any], run_dict: dict[str, Any]) -> dict[str, Any]:
    out = dict(run_dict)
    with _GRADE_LOCK:
        verdict = grade_item(item, out["a_final"])
    out.update(verdict)
    combined_txt = f"{out.get('t_think', '')} {out.get('a_final', '')}".strip()
    out["has_4gram_loop"] = has_4gram_repetition_loop(combined_txt)
    out["has_cot_spillover"] = has_cot_spillover(
        out["a_final"], truncated=bool(out.get("truncated", False))
    )
    return out


def _regrade_cached_gsm8k_row(row: dict[str, Any]) -> bool:
    """Re-grades cached GSM8K runs in-place using current grade_item; returns True if changed."""
    item = row.get("item")
    if not isinstance(item, dict) or item.get("dataset") != "gsm8k":
        return False
    changed = False
    for key, val in row.items():
        if key in ("item", "g1", "probe") or not isinstance(val, dict):
            continue
        if "a_final" not in val or "z" not in val:
            continue
        verdict = grade_item(item, val["a_final"])
        if int(val.get("z", -1)) != int(verdict["z"]) or val.get("pred") != verdict.get("pred"):
            val.update(verdict)
            changed = True
    return changed


def _format_running_metrics(rows_out: list[dict[str, Any]]) -> str:
    """Formats running overall, IFEval-Precision, and mean-token metrics for progress logs."""
    n = len(rows_out)
    if n == 0:
        return ""
    has_m2 = "m2_b256" in rows_out[-1]
    b0_acc = 100.0 * sum(int(r["b0"]["z"]) for r in rows_out) / n
    fast_acc = 100.0 * sum(int(r["fast_done"]["z"]) for r in rows_out) / n
    b1b_acc = 100.0 * sum(int(r["b1b"]["z"]) for r in rows_out) / n
    parts = [f"Acc B0={b0_acc:.1f}% Fast={fast_acc:.1f}% B1b={b1b_acc:.1f}%"]
    if has_m2:
        m2_acc = 100.0 * sum(int(r["m2_b256"]["z"]) for r in rows_out) / n
        parts[0] += f" M2_250={m2_acc:.1f}%"

    prec_rows = [r for r in rows_out if r["item"].get("slice") == "ifeval_precision"]
    if prec_rows:
        np_r = len(prec_rows)
        p_b0 = 100.0 * sum(int(r["b0"]["z"]) for r in prec_rows) / np_r
        p_b1b = 100.0 * sum(int(r["b1b"]["z"]) for r in prec_rows) / np_r
        p_str = f"IFEval-Prec(n={np_r}): B0={p_b0:.0f}% B1b={p_b1b:.0f}%"
        if has_m2:
            p_m2 = 100.0 * sum(int(r["m2_b256"]["z"]) for r in prec_rows) / np_r
            p_str += f" M2_250={p_m2:.0f}%"
        parts.append(p_str)

    mean_b1b_tok = sum(int(r["b1b"]["T_total"]) for r in rows_out) / n
    tok_str = f"MeanTok: B1b={mean_b1b_tok:.0f}"
    if has_m2:
        mean_m2_tok = sum(
            int(r["probe"]["T_probe"]) + int(r["m2_b256"]["T_total"]) for r in rows_out
        ) / n
        tok_str += f" M2_250={mean_m2_tok:.0f}"
    parts.append(tok_str)
    return " | ".join(parts)


def _format_slice_breakdown(rows_out: list[dict[str, Any]]) -> str:
    """Formats per-slice accuracy progression (B0 -> B1b [-> M2_250]) at split completion."""
    if not rows_out:
        return ""
    has_m2 = "m2_b256" in rows_out[-1]
    segs = []
    for sl in SLICE_ORDER:
        sub = [r for r in rows_out if r["item"].get("slice") == sl]
        if not sub:
            continue
        ns = len(sub)
        a_b0 = 100.0 * sum(int(r["b0"]["z"]) for r in sub) / ns
        a_b1b = 100.0 * sum(int(r["b1b"]["z"]) for r in sub) / ns
        if has_m2:
            a_m2 = 100.0 * sum(int(r["m2_b256"]["z"]) for r in sub) / ns
            segs.append(f"{sl}({ns}): {a_b0:.0f}/{a_b1b:.0f}/{a_m2:.0f}%")
        else:
            segs.append(f"{sl}({ns}): {a_b0:.0f}/{a_b1b:.0f}%")
    return " | ".join(segs)


def _is_native_engine(engine: Any) -> bool:
    """Returns True only when engine runs the live HuggingFace CBARRDualModeEngine decode path."""
    return getattr(type(engine), "_decode_raw", None) is CBARRDualModeEngine._decode_raw


def cache_split_primitives(
    engine: CBARRDualModeEngine,
    items: list[dict[str, Any]],
    cache_path: pathlib.Path,
    full_eval_modes: bool = True,
    run_calib_tiers: bool = True,
    include_b512: bool = False,
    checkpoint_every: int = 0,
    checkpoint_cb: Callable[[int, int, str, str], None] | None = None,
    calib_seed_only: bool = False,
    extra_existing: dict[str, dict[str, Any]] | None = None,
    concurrency: int = 1,
) -> list[dict[str, Any]]:
    """Executes and incrementally caches atomic primitives per item to prevent GPU re-runs (with D13-D16)."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    # Seed read-only from canonical cache (if provided) before overlaying shard-local rows
    existing: dict[str, dict[str, Any]] = dict(extra_existing or {})
    local_rows: dict[str, dict[str, Any]] = {}
    if cache_path.exists():
        for row in _load_jsonl(cache_path):
            uid_k = str(row["item"]["uid"])
            existing[uid_k] = row
            local_rows[uid_k] = row

    def _run_or_reuse_m2_row(
        item: dict[str, Any],
        g1: Any,
        b1b: dict[str, Any],
        budget_val: int,
        locus: str,
        b1b_s1: dict[str, Any] | None = None,
        s2_memo: dict[tuple[str, int], dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        if (
            not g1.anchor_clause
            and not b1b["think_exhausted"]
            and not b1b["truncated"]
            and int(b1b["T_think"]) <= budget_val
        ):
            return dict(b1b)
        return _annotate_run(
            item,
            engine.run_capped_think_and_anchor(
                item["prompt"],
                budget_b=budget_val,
                anchor_clause=g1.anchor_clause,
                max_ans_tokens=1024,
                allow_budget_force=True,
                anchor_locus=locus,
                precomputed_b1b_s1=b1b_s1,
                s2_memo=s2_memo,
            ),
        )

    def _eval_new_item(item: dict[str, Any]) -> tuple[dict[str, Any], float]:
        t_item_start = time.perf_counter()
        prompt = item["prompt"]
        g1 = run_gate1_lexical(prompt)
        # On native greedy HF backend, run Gate-2 32-token probe first and continue from
        # its live KV/DeltaNet cache to get identical b0/fast_done in 1 pass instead of 2.
        native_greedy = (
            _is_native_engine(engine)
            and float(getattr(engine, "temperature", 0.0)) == 0.0
        )
        if native_greedy:
            probe = engine.run_gate2_fast_probe(prompt, g1=g1, probe_tokens=32)
            if probe["ans_prefix"] == "":
                fast_done = _annotate_run(
                    item, engine.complete_fast_probe(probe, max_ans_tokens=1024)
                )
                b0 = dict(fast_done)
                b0["truncated"] = False
            else:
                probe.pop("_kv_state", None)
                # Patch D14: max_new_tokens=1024
                b0 = _annotate_run(
                    item, engine.run_direct_non_thinking(prompt, max_new_tokens=1024)
                )
                fast_done = _annotate_run(
                    item, engine.complete_fast_probe(probe, max_ans_tokens=1024)
                )
        else:
            # Patch D14: max_new_tokens=1024
            b0 = _annotate_run(
                item, engine.run_direct_non_thinking(prompt, max_new_tokens=1024)
            )
            probe = engine.run_gate2_fast_probe(prompt, g1=g1, probe_tokens=32)
            # Patch D15: Reuse b0 when probe has empty ans_prefix under deterministic greedy decoding
            if probe["ans_prefix"] == "":
                probe.pop("_kv_state", None)
                fast_done = dict(b0)
            else:
                fast_done = _annotate_run(
                    item, engine.complete_fast_probe(probe, max_ans_tokens=1024)
                )
        # Capture greedy B1b Stage-1 token IDs in memory to slice M2 caps without regenerating <think>,
        # plus per-item s2_memo to skip duplicate Stage-2 decoding when </think> closes early.
        b1b_s1: dict[str, Any] = {}
        s2_memo: dict[tuple[str, int], dict[str, Any]] = {}
        b1b = _annotate_run(
            item,
            engine.run_capped_think_and_anchor(
                prompt,
                budget_b=2048,
                anchor_clause="",
                max_ans_tokens=1024,
                allow_budget_force=False,
                out_s1_cache=b1b_s1,
                s2_memo=s2_memo,
            ),
        )

        rec: dict[str, Any] = {
            "item": item,
            "b0": b0,
            "probe": {k: v for k, v in probe.items() if k not in ("step_entropies", "_kv_state")},
            "fast_done": fast_done,
            "b1b": b1b,
        }

        if run_calib_tiers or full_eval_modes:
            rec["m2_b128"] = _run_or_reuse_m2_row(
                item, g1, b1b, 128, "post_stripped", b1b_s1=b1b_s1, s2_memo=s2_memo
            )
            if full_eval_modes or not calib_seed_only:
                # Patch D13: Deduct T_probe at B=250 when escalated from Gate 2 so T_probe + T_think <= 250 (OAA_250)
                b256_after_probe = max(64, min(250, 250 - int(probe["T_probe"])))
                rec["m2_b64"] = _run_or_reuse_m2_row(
                    item, g1, b1b, 64, "post_stripped", b1b_s1=b1b_s1, s2_memo=s2_memo
                )
                rec["m2_b256"] = _run_or_reuse_m2_row(
                    item,
                    g1,
                    b1b,
                    b256_after_probe,
                    "post_stripped",
                    b1b_s1=b1b_s1,
                    s2_memo=s2_memo,
                )
                # Patch D13: Cap m2_b256_direct at budget_b=250
                rec["m2_b256_direct"] = _run_or_reuse_m2_row(
                    item, g1, b1b, 250, "post_stripped", b1b_s1=b1b_s1, s2_memo=s2_memo
                )

        if full_eval_modes:
            b256_after_probe = max(64, min(250, 250 - int(probe["T_probe"])))
            rec["b1a"] = _annotate_run(item, engine.run_prompted_mode(prompt, "B1a_cot"))
            rec["b2a"] = _annotate_run(
                item, engine.run_prompted_mode(prompt, "B2a_self_select")
            )
            # Patch D15: Alias m2_pre_* = m2_* when anchor_clause == ""
            if not g1.anchor_clause:
                for k_suf in ("b64", "b128", "b256", "b256_direct"):
                    rec[f"m2_pre_{k_suf}"] = dict(rec[f"m2_{k_suf}"])
            else:
                for b_val, k_suf in (
                    (64, "b64"),
                    (128, "b128"),
                    (b256_after_probe, "b256"),
                    (250, "b256_direct"),
                ):
                    rec[f"m2_pre_{k_suf}"] = _run_or_reuse_m2_row(
                        item,
                        g1,
                        b1b,
                        b_val,
                        "pre_close",
                        b1b_s1=b1b_s1,
                        s2_memo=s2_memo,
                    )
            if include_b512:
                rec["m2_b512"] = _run_or_reuse_m2_row(
                    item, g1, b1b, 512, "post_stripped", b1b_s1=b1b_s1, s2_memo=s2_memo
                )
        return rec, (time.perf_counter() - t_item_start)

    # Caching atomic per-item primitives (rather than routed decisions) lets us evaluate all
    # B0-B2/M1/M2 variants offline and backfill --include-b512 without re-running completed items.
    rows_out: list[dict[str, Any]] = []
    upgraded_existing = False
    total_items = len(items)
    n_new = 0
    n_cached = 0
    cum_new_sec = 0.0
    t_start = time.perf_counter()
    t_last_log = t_start
    split_tag = cache_path.stem.replace("_cache", "")
    log_stride = 4 if total_items < 40 else (10 if total_items <= 100 else 25)
    eff_conc = max(1, int(concurrency))

    with cache_path.open("a", encoding="utf-8") as f_append:
        if eff_conc > 1:
            todo_new: list[dict[str, Any]] = []
            todo_b512: list[tuple[dict[str, Any], dict[str, Any]]] = []
            completed_rows: list[dict[str, Any]] = []
            for item in items:
                uid = str(item["uid"])
                if uid in existing:
                    cached_row = existing[uid]
                    if _regrade_cached_gsm8k_row(cached_row) and uid in local_rows:
                        upgraded_existing = True
                    if include_b512 and full_eval_modes and "m2_b512" not in cached_row:
                        todo_b512.append((item, cached_row))
                    else:
                        n_cached += 1
                        completed_rows.append(cached_row)
                else:
                    todo_new.append(item)

            if todo_b512:
                def _run_b512_task(pair: tuple[dict[str, Any], dict[str, Any]]) -> tuple[str, dict[str, Any]]:
                    it_b, row_b = pair
                    g1_b = run_gate1_lexical(it_b["prompt"])
                    row_b["m2_b512"] = _run_or_reuse_m2_row(
                        it_b, g1_b, row_b["b1b"], 512, "post_stripped"
                    )
                    return str(it_b["uid"]), row_b

                with ThreadPoolExecutor(max_workers=min(eff_conc, len(todo_b512))) as pool:
                    futs_b = [pool.submit(_run_b512_task, pair) for pair in todo_b512]
                    for fut in as_completed(futs_b):
                        uid_b, row_b = fut.result()
                        local_rows[uid_b] = row_b
                        existing[uid_b] = row_b
                        upgraded_existing = True
                        n_cached += 1
                        completed_rows.append(row_b)

            if todo_new:
                print(
                    f"[{split_tag}] Concurrent dispatch: {len(todo_new)} new items "
                    f"(cached={n_cached}, concurrency={min(eff_conc, len(todo_new))})",
                    flush=True,
                )
                with ThreadPoolExecutor(max_workers=min(eff_conc, len(todo_new))) as pool:
                    fut_map = {pool.submit(_eval_new_item, it): it for it in todo_new}
                    for fut in as_completed(fut_map):
                        it = fut_map[fut]
                        uid = str(it["uid"])
                        item_slice = str(it.get("slice", ""))
                        try:
                            rec, dt_item = fut.result()
                        except Exception as exc:
                            print(
                                hl(
                                    f"[ERROR] Failed in {split_tag} at uid={uid}: {exc}",
                                    "red",
                                ),
                                file=sys.stderr,
                                flush=True,
                            )
                            raise
                        f_append.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        f_append.flush()
                        existing[uid] = rec
                        local_rows[uid] = rec
                        n_new += 1
                        cum_new_sec += dt_item
                        completed_rows.append(rec)
                        done_cnt = len(completed_rows)
                        now = time.perf_counter()
                        if done_cnt < total_items and (
                            n_new == 1
                            or (n_new % log_stride == 0)
                            or ((now - t_last_log) >= 20.0)
                        ):
                            elapsed = now - t_start
                            wall_rate = elapsed / max(1, n_new)
                            eta_s = wall_rate * max(0, len(todo_new) - n_new)
                            verdict = f"{int(rec['b0']['z'])}/{int(rec['fast_done']['z'])}/{int(rec['b1b']['z'])}"
                            tok_tag = f"b1b={int(rec['b1b']['T_total'])}t"
                            if "m2_b256" in rec:
                                verdict += f"/{int(rec['m2_b256']['z'])}"
                                tok_tag += f",m2={int(rec['probe']['T_probe']) + int(rec['m2_b256']['T_total'])}t"
                            print(
                                f"[{split_tag} {done_cnt}/{total_items}] new={n_new} cached={n_cached} "
                                f"elapsed={elapsed:.1f}s | wall={wall_rate:.2f}s/it eta={eta_s:.0f}s | "
                                f"{item_slice}:{uid} dt={dt_item:.1f}s z={verdict} {tok_tag}\n"
                                f"  {_format_running_metrics(completed_rows)}",
                                flush=True,
                            )
                            t_last_log = now
                        if (
                            checkpoint_cb is not None
                            and checkpoint_every > 0
                            and done_cnt < total_items
                            and (n_new % checkpoint_every == 0)
                        ):
                            checkpoint_cb(
                                done_cnt,
                                total_items,
                                _format_running_metrics(completed_rows),
                                _format_slice_breakdown(completed_rows),
                            )
            rows_out = [existing[str(it["uid"])] for it in items]
        else:
            for idx, item in enumerate(items, start=1):
                uid = item["uid"]
                item_slice = str(item.get("slice", ""))
                is_new_item = False
                dt_item = 0.0
                try:
                    if uid in existing:
                        cached_row = existing[uid]
                        if _regrade_cached_gsm8k_row(cached_row) and uid in local_rows:
                            upgraded_existing = True
                        if include_b512 and full_eval_modes and "m2_b512" not in cached_row:
                            g1 = run_gate1_lexical(item["prompt"])
                            cached_row["m2_b512"] = _run_or_reuse_m2_row(
                                item, g1, cached_row["b1b"], 512, "post_stripped"
                            )
                            local_rows[uid] = cached_row
                            upgraded_existing = True
                        n_cached += 1
                        rec = cached_row
                        rows_out.append(cached_row)
                    else:
                        is_new_item = True
                        rec, dt_item = _eval_new_item(item)
                        f_append.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        f_append.flush()
                        existing[uid] = rec
                        local_rows[uid] = rec
                        n_new += 1
                        cum_new_sec += dt_item
                        rows_out.append(rec)
                        if n_new % 16 == 0:
                            _release_accelerator_cache(str(getattr(engine, "device", "cpu")))

                    now = time.perf_counter()
                    should_log = False
                    if idx < total_items:
                        if is_new_item:
                            should_log = (
                                idx == 1
                                or (idx % log_stride == 0)
                                or ((now - t_last_log) >= 20.0)
                            )
                        elif idx % 50 == 0 and (now - t_last_log) >= 15.0:
                            should_log = True

                    if should_log:
                        elapsed = now - t_start
                        avg_s = (cum_new_sec / n_new) if n_new > 0 else 0.0
                        eta_str = (
                            f" | avg={avg_s:.1f}s/it eta={avg_s * (total_items - idx):.0f}s"
                            if n_new > 0
                            else ""
                        )
                        if is_new_item:
                            verdict = f"{int(rec['b0']['z'])}/{int(rec['fast_done']['z'])}/{int(rec['b1b']['z'])}"
                            tok_tag = f"b1b={int(rec['b1b']['T_total'])}t"
                            if "m2_b256" in rec:
                                verdict += f"/{int(rec['m2_b256']['z'])}"
                                tok_tag += f",m2={int(rec['probe']['T_probe']) + int(rec['m2_b256']['T_total'])}t"
                            item_info = (
                                f" | {item_slice}:{uid} dt={dt_item:.1f}s "
                                f"z={verdict} {tok_tag}"
                            )
                        else:
                            item_info = f" | {item_slice}:{uid} (cached)"
                        print(
                            f"[{split_tag} {idx}/{total_items}] new={n_new} cached={n_cached} "
                            f"elapsed={elapsed:.1f}s{eta_str}{item_info}\n"
                            f"  {_format_running_metrics(rows_out)}",
                            flush=True,
                        )
                        t_last_log = now
                    if (
                        checkpoint_cb is not None
                        and checkpoint_every > 0
                        and is_new_item
                        and idx < total_items
                        and (n_new % checkpoint_every == 0)
                    ):
                        checkpoint_cb(
                            idx,
                            total_items,
                            _format_running_metrics(rows_out),
                            _format_slice_breakdown(rows_out),
                        )
                except Exception as exc:
                    print(
                        hl(
                            f"[ERROR] Failed in {split_tag} at item {idx}/{total_items} uid={uid}: {exc}",
                            "red",
                        ),
                        file=sys.stderr,
                        flush=True,
                    )
                    raise

    # Persist backfilled m2_b512 entries atomically without duplicating read-only canonical rows
    if upgraded_existing:
        tmp_path = cache_path.with_suffix(".jsonl.tmp")
        with tmp_path.open("w", encoding="utf-8") as f_tmp:
            for row in local_rows.values():
                f_tmp.write(json.dumps(row, ensure_ascii=False) + "\n")
        tmp_path.replace(cache_path)

    total_elapsed = time.perf_counter() - t_start
    print(
        hl(
            f"[{split_tag}] completed {total_items} items (new={n_new}, cached={n_cached}) "
            f"in {total_elapsed:.1f}s",
            "green",
        )
        + f" | {_format_running_metrics(rows_out)}",
        flush=True,
    )
    slice_line = _format_slice_breakdown(rows_out)
    if slice_line:
        fmt_tag = "B0/B1b/M2_250" if (rows_out and "m2_b256" in rows_out[-1]) else "B0/B1b"
        print(hl(f"[{split_tag} slices ({fmt_tag})]", "cyan") + f" {slice_line}", flush=True)
    return rows_out


def _load_uid_map(cache_path: pathlib.Path) -> dict[str, dict[str, Any]]:
    """Loads a JSONL item cache keyed by item UID without mutating disk state."""
    out: dict[str, dict[str, Any]] = {}
    if cache_path.exists():
        for row in _load_jsonl(cache_path):
            out[str(row["item"]["uid"])] = row
    return out


def run_section6_diagnostics(
    engine: CBARRDualModeEngine,
    diag_items: list[dict[str, Any]],
    gsm_seed_items: list[dict[str, Any]],
    out_dir: pathlib.Path,
    mode_cb: Callable[[str, dict[str, Any]], None] | None = None,
    shard_dir: pathlib.Path | None = None,
    concurrency: int = 1,
) -> dict[str, Any]:
    """Runs Causal Diagnostic Controls (Trace Stripping vs. Post-Think Re-Anchoring) on E_hurt."""
    filler_text = " ".join(x.get("rationale_gold", "") for x in gsm_seed_items)
    filler_ids = (
        engine.tok.encode(filler_text, add_special_tokens=False)
        if getattr(engine, "tok", None) is not None
        else []
    )
    eff_conc = max(1, int(concurrency))

    # Identify E_hurt: items where thinking directly caused failure (Pass(B0)=1 and Fail(B1b)=0).
    # strict341 is a subset of diag491, so sharing diag_ehurt_cache + diag_controls_cache avoids recompute.
    e_hurt: list[dict[str, Any]] = []
    canonical_cache_path = out_dir / "diag_ehurt_cache.jsonl"
    if shard_dir is not None:
        canon_ehurt = _load_uid_map(canonical_cache_path)
        cache_path = shard_dir / "diag_ehurt_cache.jsonl"
        cached_rows = cache_split_primitives(
            engine,
            diag_items,
            cache_path,
            full_eval_modes=False,
            run_calib_tiers=False,
            extra_existing=canon_ehurt,
            concurrency=eff_conc,
        )
    else:
        cached_rows = cache_split_primitives(
            engine,
            diag_items,
            canonical_cache_path,
            full_eval_modes=False,
            run_calib_tiers=False,
            concurrency=eff_conc,
        )
    for row in cached_rows:
        if int(row["b0"]["z"]) == 1 and int(row["b1b"]["z"]) == 0 and row["b1b"]["t_think"]:
            e_hurt.append(row)

    canonical_controls_path = out_dir / "diag_controls_cache.jsonl"
    controls_cache_path = (
        shard_dir / "diag_controls_cache.jsonl"
        if shard_dir is not None
        else canonical_controls_path
    )
    cached_controls: dict[tuple[str, str], dict[str, Any]] = {}
    for p_ctrl in (
        (canonical_controls_path, controls_cache_path)
        if shard_dir is not None
        else (controls_cache_path,)
    ):
        if p_ctrl.exists():
            for rec in _load_jsonl(p_ctrl):
                cached_controls[(str(rec["uid"]), str(rec["mode"]))] = rec

    modes = (
        "A1_strip",
        "B2a_post_anchor",
        "B1_pre_anchor",
        "B2b_post_raw",
        "A2_math_swap",
        "B3_early_cut_no_anchor",
    )
    per_mode_z: dict[str, list[int]] = {}
    summary: dict[str, Any] = {}

    can_reuse_b2_post = _is_native_engine(engine)
    b2a_raw_cache: dict[str, str] = {}
    with controls_cache_path.open("a", encoding="utf-8") as f_ctrl:
        print(
            f"[diag_controls] E_hurt={len(e_hurt)} items across {len(modes)} causal controls",
            flush=True,
        )
        for m in modes:
            t_mode = time.perf_counter()
            all_pass, inh_pass, str_pass = [], [], []

            def _eval_diag_row(row: dict[str, Any], mode_name: str = m) -> dict[str, Any]:
                uid_r = str(row["item"]["uid"])
                ans: str | None = None
                if mode_name == "B2b_post_raw" and can_reuse_b2_post and uid_r in b2a_raw_cache:
                    g1 = run_gate1_lexical(row["item"]["prompt"])
                    cb_strip, _ = engine._build_reanchor_for_engine(
                        False, g1.anchor_clause, "post_stripped"
                    )
                    cb_raw, vis_raw = engine._build_reanchor_for_engine(
                        False, g1.anchor_clause, "post_raw"
                    )
                    if cb_strip == cb_raw and vis_raw:
                        ans = f"{vis_raw}{b2a_raw_cache[uid_r]}"
                if ans is None:
                    try:
                        ans = engine.run_diagnostic_control(
                            row["item"]["prompt"], row["b1b"]["t_think"], filler_ids, mode=mode_name
                        )
                    except Exception as exc:
                        print(
                            f"[ERROR] diag control {mode_name} failed at uid={uid_r}: {exc}",
                            file=sys.stderr,
                            flush=True,
                        )
                        raise
                with _GRADE_LOCK:
                    g_val = grade_item(row["item"], ans)
                return {"uid": uid_r, "mode": mode_name, "a_final": ans, "grade": g_val}

            uncached_rows = [row for row in e_hurt if (str(row["item"]["uid"]), m) not in cached_controls]
            if uncached_rows:
                if eff_conc > 1:
                    with ThreadPoolExecutor(max_workers=min(eff_conc, len(uncached_rows))) as pool:
                        futs_d = [pool.submit(_eval_diag_row, row) for row in uncached_rows]
                        for fut in as_completed(futs_d):
                            rec_c = fut.result()
                            uid_c = str(rec_c["uid"])
                            if m == "B2a_post_anchor" and can_reuse_b2_post:
                                b2a_raw_cache[uid_c] = str(rec_c["a_final"])
                            cached_controls[(uid_c, m)] = rec_c
                            f_ctrl.write(json.dumps(rec_c, ensure_ascii=False) + "\n")
                            f_ctrl.flush()
                else:
                    for row in uncached_rows:
                        rec_c = _eval_diag_row(row)
                        uid_c = str(rec_c["uid"])
                        if m == "B2a_post_anchor" and can_reuse_b2_post:
                            b2a_raw_cache[uid_c] = str(rec_c["a_final"])
                        cached_controls[(uid_c, m)] = rec_c
                        f_ctrl.write(json.dumps(rec_c, ensure_ascii=False) + "\n")
                        f_ctrl.flush()

            for row in e_hurt:
                uid = str(row["item"]["uid"])
                g = cached_controls[(uid, m)]["grade"]
                all_pass.append(int(g["z"]))
                if g.get("inhibition_strict_all") is not None:
                    inh_pass.append(int(g["inhibition_strict_all"]))
                if g.get("structural_strict_all") is not None:
                    str_pass.append(int(g["structural_strict_all"]))

            _, w_lo, w_hi = wilson_ci(sum(all_pass), len(all_pass))
            per_mode_z[m] = all_pass
            summary[m] = {
                "n_ehurt": len(e_hurt),
                "overall_pass_count": int(sum(all_pass)),
                "overall_recovery_pct": 100.0 * float(np.mean(all_pass)) if all_pass else 0.0,
                "overall_wilson_ci95": [100.0 * w_lo, 100.0 * w_hi],
                "inhibition_recovery_pct": 100.0 * float(np.mean(inh_pass)) if inh_pass else 0.0,
                "structural_recovery_pct": 100.0 * float(np.mean(str_pass)) if str_pass else 0.0,
            }
            print(
                f"[diag_controls] {m}: {summary[m]['overall_recovery_pct']:.1f}% "
                f"({summary[m]['overall_pass_count']}/{len(e_hurt)}) in {time.perf_counter() - t_mode:.1f}s",
                flush=True,
            )
            if mode_cb is not None and len(e_hurt) > 0:
                mode_cb(m, dict(summary))

    ca = compute_causal_decomposition(
        z_strip=per_mode_z["A1_strip"],
        z_post_anchor=per_mode_z["B2a_post_anchor"],
        z_pre_anchor=per_mode_z["B1_pre_anchor"],
        z_post_raw=per_mode_z["B2b_post_raw"],
    )
    summary["causal_attribution"] = ca
    print(
        hl("[diag_controls Causal Attribution]", "cyan")
        + f" rho_recency={100*float(ca.get('rho_recency', 0.0)):.1f}% | "
        + f"rho_interference={100*float(ca.get('rho_interference', 0.0)):.1f}%",
        flush=True,
    )
    return summary


def _format_latex_row(label: str, t: dict[str, Any], sig: str = "") -> str:
    s_cols = " & ".join(f"{100.0 * t['slice_acc'][s]:.1f}" for s in SLICE_ORDER)
    return (
        f"{label} & {s_cols} & {100.0 * t['macro_acc']:.1f}{sig} & "
        f"{100.0 * t['oaa_250']:.1f} & {100.0 * t['auc_oaa_2048']:.1f} & "
        f"{100.0 * t['u_005']:.1f} & {t['mean_t_tot']:.0f} / {t['mean_calls']:.2f} \\\\"
    )


def _build_engine(
    model_id: str,
    device_arg: str,
    use_mock: bool,
    dtype_arg: str = "auto",
    temperature: float = 0.0,
    top_p: float = 1.0,
    presence_penalty: float = 0.0,
    sampling_seed: int = 42,
    local_files_only: bool = False,
    stage2_bridge: str = "classic",
    reasoning_effort: str | None = None,
    device_map: str | None = None,
    offload_ple_cpu: bool = False,
    vllm_urls: str | list[str] | None = None,
) -> Any:
    if use_mock:
        from scripts.run_smoke_test import MockDualModeEngine

        eng = MockDualModeEngine(
            model_id,
            temperature=temperature,
            top_p=top_p,
            presence_penalty=presence_penalty,
            sampling_seed=sampling_seed,
            stage2_bridge=stage2_bridge,
        )
        eng.reasoning_effort = reasoning_effort
        return eng
    eff_vllm_urls = (
        parse_vllm_urls(None)
        if vllm_urls is None
        else parse_vllm_urls(vllm_urls, allow_env_fallback=False)
    )
    if eff_vllm_urls:
        return CBARRVLLMEngine(
            model_id,
            base_urls=eff_vllm_urls,
            temperature=temperature,
            top_p=top_p,
            presence_penalty=presence_penalty,
            sampling_seed=sampling_seed,
            local_files_only=local_files_only,
            stage2_bridge=stage2_bridge,
            reasoning_effort=reasoning_effort,
        )
    dev, dtype = resolve_device_and_dtype(device_arg, dtype_arg)
    return CBARRDualModeEngine(
        model_id,
        device=dev,
        dtype=dtype,
        temperature=temperature,
        top_p=top_p,
        presence_penalty=presence_penalty,
        sampling_seed=sampling_seed,
        local_files_only=local_files_only,
        stage2_bridge=stage2_bridge,
        reasoning_effort=reasoning_effort,
        device_map=device_map,
        offload_ple_cpu=offload_ple_cpu,
    )


class _TokenizerOnlyEngine:
    """Lightweight tokenizer wrapper used when --merge-shards finalizes 100% cached outputs."""

    def __init__(self, model_id: str, local_files_only: bool = False) -> None:
        from transformers import AutoTokenizer
        from src.engine import is_qwen4_model

        self.model_id = model_id
        self.device = "cpu"
        is_q4 = is_qwen4_model(model_id)
        allow_rc = ("nemotron" in model_id.lower()) or is_q4

        def _load(local_only: bool) -> Any:
            rc_order = (True, False) if is_q4 else ((False, True) if allow_rc else (False,))
            last_exc: Exception | None = None
            for trust_rc in rc_order:
                try:
                    kw: dict[str, Any] = {"local_files_only": local_only}
                    if trust_rc:
                        kw["trust_remote_code"] = True
                    return AutoTokenizer.from_pretrained(model_id, **kw)
                except Exception as exc:
                    last_exc = exc
            assert last_exc is not None
            raise last_exc

        try:
            self.tok = _load(local_files_only)
        except Exception:
            if local_files_only:
                self.tok = None
            else:
                try:
                    self.tok = _load(True)
                except Exception:
                    self.tok = None


_DIAG_MODES: tuple[str, ...] = (
    "A1_strip",
    "B2a_post_anchor",
    "B1_pre_anchor",
    "B2b_post_raw",
    "A2_math_swap",
    "B3_early_cut_no_anchor",
)


def merge_shard_caches(
    out_dir: pathlib.Path,
    seed_items: list[dict[str, Any]],
    dev_items: list[dict[str, Any]],
    eval_items: list[dict[str, Any]],
    diag_items: list[dict[str, Any]],
) -> dict[str, int]:
    """Merges sharded per-GPU JSONL caches atomically back into canonical item-ordered caches."""
    shards_root = out_dir / "shards"
    shard_dirs = sorted(p for p in shards_root.glob("shard_*") if p.is_dir()) if shards_root.is_dir() else []
    merged_counts: dict[str, int] = {}

    split_specs: tuple[tuple[str, list[dict[str, Any]]], ...] = (
        ("seed_60_cache.jsonl", seed_items),
        ("dev_60_cache.jsonl", dev_items),
        ("eval_450_cache.jsonl", eval_items),
        ("diag_ehurt_cache.jsonl", diag_items),
    )
    for fname, items in split_specs:
        canon_path = out_dir / fname
        shard_files = [sd / fname for sd in shard_dirs if (sd / fname).is_file()]
        if not shard_files:
            continue
        by_uid: dict[str, dict[str, Any]] = {}
        for src_p in (canon_path, *shard_files):
            if not src_p.is_file():
                continue
            for row in _load_jsonl(src_p):
                uid = str(row["item"]["uid"])
                if uid in by_uid:
                    merged = dict(by_uid[uid])
                    merged.update(row)
                    by_uid[uid] = merged
                else:
                    by_uid[uid] = row

        ordered_uids = [str(it["uid"]) for it in items]
        seen: set[str] = set()
        rows_sorted: list[dict[str, Any]] = []
        for u in ordered_uids:
            if u in by_uid and u not in seen:
                rows_sorted.append(by_uid[u])
                seen.add(u)
        for u in sorted(by_uid):
            if u not in seen:
                rows_sorted.append(by_uid[u])
                seen.add(u)

        tmp_p = canon_path.with_suffix(".jsonl.tmp")
        with tmp_p.open("w", encoding="utf-8") as fh:
            for row in rows_sorted:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        tmp_p.replace(canon_path)
        merged_counts[fname] = len(rows_sorted)

    ctrl_canon = out_dir / "diag_controls_cache.jsonl"
    ctrl_shards = [sd / "diag_controls_cache.jsonl" for sd in shard_dirs if (sd / "diag_controls_cache.jsonl").is_file()]
    if ctrl_shards:
        by_key: dict[tuple[str, str], dict[str, Any]] = {}
        for src_p in (ctrl_canon, *ctrl_shards):
            if not src_p.is_file():
                continue
            for rec in _load_jsonl(src_p):
                by_key[(str(rec["uid"]), str(rec["mode"]))] = rec
        mode_rank = {m: i for i, m in enumerate(_DIAG_MODES)}
        uid_rank = {str(it["uid"]): i for i, it in enumerate(diag_items)}
        sorted_keys = sorted(
            by_key,
            key=lambda kv: (mode_rank.get(kv[1], 99), uid_rank.get(kv[0], 10**9), kv[0]),
        )
        tmp_c = ctrl_canon.with_suffix(".jsonl.tmp")
        with tmp_c.open("w", encoding="utf-8") as fh:
            for k in sorted_keys:
                fh.write(json.dumps(by_key[k], ensure_ascii=False) + "\n")
        tmp_c.replace(ctrl_canon)
        merged_counts["diag_controls_cache.jsonl"] = len(sorted_keys)

    return merged_counts


def _load_uid_map_union(
    out_dir: pathlib.Path, fname: str, include_shards: bool = False
) -> dict[str, dict[str, Any]]:
    merged = _load_uid_map(out_dir / fname)
    if include_shards and (out_dir / "shards").is_dir():
        for sd in sorted((out_dir / "shards").glob("shard_*")):
            if (sd / fname).is_file():
                for row in _load_jsonl(sd / fname):
                    merged[str(row["item"]["uid"])] = row
    return merged


def _is_model_fully_cached(
    out_dir: pathlib.Path,
    seed_items: list[dict[str, Any]],
    dev_items: list[dict[str, Any]],
    eval_items: list[dict[str, Any]],
    diag_items: list[dict[str, Any]],
    calibrate_only: bool,
    include_b512: bool,
    include_shards: bool = False,
) -> bool:
    seed_map = _load_uid_map_union(out_dir, "seed_60_cache.jsonl", include_shards)
    dev_map = _load_uid_map_union(out_dir, "dev_60_cache.jsonl", include_shards)
    if not all(str(x["uid"]) in seed_map for x in seed_items):
        return False
    if not all(str(x["uid"]) in dev_map for x in dev_items):
        return False
    if calibrate_only:
        return True

    eval_map = _load_uid_map_union(out_dir, "eval_450_cache.jsonl", include_shards)
    for x in eval_items:
        u = str(x["uid"])
        if u not in eval_map:
            return False
        if include_b512 and "m2_b512" not in eval_map[u]:
            return False

    ehurt_map = _load_uid_map_union(out_dir, "diag_ehurt_cache.jsonl", include_shards)
    ehurt_uids: list[str] = []
    for x in diag_items:
        u = str(x["uid"])
        if u not in ehurt_map:
            return False
        row = ehurt_map[u]
        if int(row["b0"]["z"]) == 1 and int(row["b1b"]["z"]) == 0 and row["b1b"]["t_think"]:
            ehurt_uids.append(u)

    if not ehurt_uids:
        return True
    ctrl_sources = [out_dir / "diag_controls_cache.jsonl"]
    if include_shards and (out_dir / "shards").is_dir():
        ctrl_sources.extend(sorted((out_dir / "shards").glob("shard_*/diag_controls_cache.jsonl")))
    ctrl_keys: set[tuple[str, str]] = set()
    for cp in ctrl_sources:
        if cp.is_file():
            for rec in _load_jsonl(cp):
                ctrl_keys.add((str(rec["uid"]), str(rec["mode"])))
    if not ctrl_keys:
        return False
    for u in ehurt_uids:
        for m in _DIAG_MODES:
            if (u, m) not in ctrl_keys:
                return False
    return True


def _resolve_m2_b512(
    row: dict[str, Any], params: CalibratedRouterParams
) -> dict[str, Any]:
    """Resolves Contingency R3 M2_B512 variant reusing Gate 1/2 routing rules with B=512 slow cap."""
    from src.routers import score_gate2_probability

    g1 = run_gate1_lexical(row["item"]["prompt"])
    probe = row["probe"]
    if g1.phi_prec == 1 and g1.phi_plan == 0 and g1.phi_sym == 0:
        return row["b0"]
    slow = row["m2_b512"]
    if g1.phi_plan == 1:
        return slow
    if score_gate2_probability(g1, probe, params) >= params.tau_prob:
        merged = dict(slow)
        merged["T_probe"] = probe["T_probe"]
        merged["T_total"] = probe["T_probe"] + slow["T_total"]
        merged["calls"] = 2
        merged["latency_ms"] = probe["latency_ms"] + slow["latency_ms"]
        return merged
    return row["fast_done"]


def _build_calibration_summary(
    model_id: str,
    seed_rows: list[dict[str, Any]],
    dev_rows: list[dict[str, Any]],
    params: CalibratedRouterParams,
    tau_sweep: list[dict[str, float]] | None = None,
    lam_utility: float = 0.05,
    norm_tokens: float = 250.0,
) -> dict[str, Any]:
    """Summarizes Stage-0/1 calibration, Gate 2 classification metrics, and Contingency R1 status."""
    dev_items = [r["item"] for r in dev_rows]
    # Note: dev_rows lack full_eval_modes ('b1a'/'b2a'/'m2_pre_*'), so evaluate dev M2/B0/B1b directly
    dev_m2_runs: list[dict[str, Any]] = []
    dev_b1b_runs: list[dict[str, Any]] = []
    dev_b0_runs: list[dict[str, Any]] = []
    from src.routers import _get_slow_rec, score_gate2_probability, select_tiered_budget

    gate1_skip_dev = 0
    gate2_esc_dev = 0
    for row in dev_rows:
        prompt_str = row["item"]["prompt"]
        g1 = row["g1"]
        probe = row["probe"]
        dev_b0_runs.append(row["b0"])
        dev_b1b_runs.append(row["b1b"])
        if g1.phi_prec == 1 and g1.phi_plan == 0 and g1.phi_sym == 0:
            gate1_skip_dev += 1
            dev_m2_runs.append(row["b0"])
        elif g1.phi_plan == 1:
            gate2_esc_dev += 1
            b_dir = select_tiered_budget(prompt_str, g1, None, params.tau_h_high)
            dev_m2_runs.append(_get_slow_rec(row, b_dir, direct=True, prefix="m2"))
        elif score_gate2_probability(g1, probe, params) >= params.tau_prob:
            gate2_esc_dev += 1
            b_esc = select_tiered_budget(prompt_str, g1, probe, params.tau_h_high)
            slow = _get_slow_rec(row, b_esc, direct=False, prefix="m2")
            merged = dict(slow)
            merged["T_probe"] = probe["T_probe"]
            merged["T_total"] = probe["T_probe"] + slow["T_total"]
            merged["calls"] = 2
            merged["latency_ms"] = probe["latency_ms"] + slow["latency_ms"]
            dev_m2_runs.append(merged)
        else:
            dev_m2_runs.append(row["fast_done"])

    dev_m2_table = evaluate_system_table(
        dev_items, dev_m2_runs, lam_utility=lam_utility, norm_tokens=norm_tokens
    )
    dev_b1b_table = evaluate_system_table(
        dev_items, dev_b1b_runs, lam_utility=lam_utility, norm_tokens=norm_tokens
    )
    dev_b0_table = evaluate_system_table(
        dev_items, dev_b0_runs, lam_utility=lam_utility, norm_tokens=norm_tokens
    )
    clf_diag = compute_calibration_diagnostics(seed_rows, dev_rows, params, tau_sweep=tau_sweep)
    crc_dev = compute_conformal_risk_bounds(
        z_base=dev_b1b_table["z_vec"],
        z_method=dev_m2_table["z_vec"],
        alpha_delta=0.05,
        n_grid=len(tau_sweep) if tau_sweep else 29,
    )

    r1_in_range = 0.20 <= params.m2_escalation_rate_dev <= 0.85
    tau_at_boundary = params.tau_prob <= 0.16 or params.tau_prob >= 0.84
    return {
        "model": model_id,
        "n_seed": len(seed_rows),
        "n_dev": len(dev_rows),
        "calibrated_params": params.__dict__,
        "classifier_metrics": clf_diag,
        "conformal_risk_dev": crc_dev,
        "dev_gate1_skip_rate": gate1_skip_dev / max(1, len(dev_rows)),
        "dev_escalation_rate": gate2_esc_dev / max(1, len(dev_rows)),
        "contingency_r1_ok": r1_in_range,
        "tau_prob_near_boundary": tau_at_boundary,
        "dev_summary": {
            "B0": {k: v for k, v in dev_b0_table.items() if k not in ("z_vec", "u_vec")},
            "B1b": {k: v for k, v in dev_b1b_table.items() if k not in ("z_vec", "u_vec")},
            "M2": {k: v for k, v in dev_m2_table.items() if k not in ("z_vec", "u_vec")},
        },
    }


def _print_calibration_report(calib_summary: dict[str, Any]) -> None:
    """Prints highlighted Gate-2 training Precision/Recall/F1/ROC-AUC and dev router scores."""
    params_d = calib_summary["calibrated_params"]
    cm = calib_summary.get("classifier_metrics", {})
    tr05 = cm.get("seed_train_at_05", {})
    tr_t = cm.get("seed_train_at_tau", {})
    dv_all = cm.get("dev_all_at_tau", {})
    dv_g2 = cm.get("dev_gate2_at_tau", {})
    tau_val = params_d["tau_prob"]
    r1_ok = bool(calib_summary["contingency_r1_ok"])
    r1_tag = hl("OK", "green") if r1_ok else hl("WARN", "yellow")
    print(banner(f"CALIBRATION & GATE-2 TRAINING REPORT: {calib_summary['model']}", "cyan"), flush=True)
    print(
        f"[calib] tau_prob={hl(f'{tau_val:.3f}', 'bold')} "
        f"tau_h_high={params_d['tau_h_high']:.3f} dev_esc={params_d['m2_escalation_rate_dev']:.3f} "
        f"g1_skip={calib_summary['dev_gate1_skip_rate']:.3f} (R1={r1_tag})",
        flush=True,
    )
    if tr05:
        print(
            hl(f"  Gate-2 Train (seed_{calib_summary['n_seed']}, thr=0.50):", "yellow")
            + f" Acc={100*tr05['accuracy']:.1f}% Prec={100*tr05['precision']:.1f}% "
            + f"Rec={100*tr05['recall']:.1f}% F1={100*tr05['f1']:.1f}% "
            + f"ROC-AUC={tr05['roc_auc']:.3f} (pos={tr05['pos_count']}/{tr05['n']})",
            flush=True,
        )
    if tr_t:
        print(
            hl(f"  Gate-2 Train (seed_{calib_summary['n_seed']}, tau={tau_val:.3f}):", "yellow")
            + f" Acc={100*tr_t['accuracy']:.1f}% Prec={100*tr_t['precision']:.1f}% "
            + f"Rec={100*tr_t['recall']:.1f}% F1={100*tr_t['f1']:.1f}% "
            + f"pred_pos={100*tr_t['pred_pos_rate']:.1f}%",
            flush=True,
        )
    if dv_all:
        best_u = cm.get("best_dev_utility_u005")
        u_str = f" | Best U_0.05={100*best_u:.1f}%" if best_u is not None else ""
        print(
            hl(f"  Gate-2 Val   (dev_{calib_summary['n_dev']} all, tau={tau_val:.3f}):", "cyan")
            + f" Acc={100*dv_all['accuracy']:.1f}% Prec={100*dv_all['precision']:.1f}% "
            + f"Rec={100*dv_all['recall']:.1f}% F1={100*dv_all['f1']:.1f}% "
            + f"ROC-AUC={dv_all['roc_auc']:.3f}{u_str}",
            flush=True,
        )
    if dv_g2 and dv_g2.get("n", 0) > 0:
        print(
            hl(f"  Gate-2 Val   (Gate-2 subset n={dv_g2['n']}, tau={tau_val:.3f}):", "cyan")
            + f" Acc={100*dv_g2['accuracy']:.1f}% Prec={100*dv_g2['precision']:.1f}% "
            + f"Rec={100*dv_g2['recall']:.1f}% F1={100*dv_g2['f1']:.1f}% "
            + f"ROC-AUC={dv_g2['roc_auc']:.3f}",
            flush=True,
        )
    ds = calib_summary.get("dev_summary", {})
    for name in ("B0", "B1b", "M2"):
        if name in ds:
            t = ds[name]
            ip = 100.0 * float(t["slice_acc"].get("ifeval_precision", 0.0))
            line = (
                f"  Dev {name:3s}: Macro={100*t['macro_acc']:.1f}% | "
                f"IFEval-Prec={ip:.1f}% | OAA_250={100*t['oaa_250']:.1f}% | "
                f"U_0.05={100*t['u_005']:.1f}% | MeanTok={t['mean_t_tot']:.0f} "
                f"(calls={t['mean_calls']:.2f})"
            )
            print(hl(line, "green") if name == "M2" else line, flush=True)


def _emit_step_checkpoint(
    args: argparse.Namespace,
    step_label: str,
    run_wall_sec: float,
    note: str = "",
) -> None:
    """Updates EXPERIMENT_LOG.md / telemetry JSONL (and optionally pushes) at each training step."""
    if not (args.exp_log or args.run_id):
        return
    run_id = args.run_id.strip() or f"matrix_{args.model.replace('/', '__')}"
    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "log_experiment.py"),
        "--run-id",
        run_id,
        "--status",
        f"RUNNING ({step_label})",
        "--loop-name",
        step_label,
        "--command",
        "scripts/run_matrix.py",
        "--out-dir",
        str(args.out_dir),
        "--total-sec",
        f"{max(0.0, run_wall_sec):.2f}",
        "--upsert",
    ]
    if args.timings_file:
        cmd.extend(["--timings-file", args.timings_file])
    if args.log_file:
        cmd.extend(["--log-file", args.log_file])
    if args.params_json:
        cmd.extend(["--params-json", args.params_json])
    if args.exp_log:
        cmd.extend(["--md-log", args.exp_log])
    if note:
        cmd.extend(["--notes", note])
    if args.git_push and args.exp_log:
        cmd.append("--git-push")
        if args.git_branch:
            cmd.extend(["--git-branch", args.git_branch])
    proc = subprocess.run(cmd, cwd=str(ROOT), check=False)
    if proc.returncode != 0:
        print(
            hl(f"[WARN] Step checkpoint failed at '{step_label}' (exit={proc.returncode})", "yellow"),
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full C-BARR evaluation matrix.")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3.5-4B")
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--out-dir", type=str, default="outputs")
    parser.add_argument("--strict-diag", action="store_true", help="Use 341 eval-disjoint pool")
    parser.add_argument(
        "--calibrate-only",
        action="store_true",
        help="Run seed_60 + dev_60 calibration, write calibration_summary.json, and exit.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Target device ('auto', 'cuda', 'mps', 'cpu', or 'cuda:N').",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="auto",
        help="Model precision ('auto', 'bfloat16', 'float16', or 'float32').",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Use offline MockDualModeEngine for CPU end-to-end verification.",
    )
    parser.add_argument(
        "--include-b512",
        action="store_true",
        help="Also cache/evaluate auxiliary M2_B512 sweep point (Contingency R3).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for calibrator, B2b, and sampling.")
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Sampling temperature (0.0 = greedy; >0 enables stochastic R6 validation).",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=1.0,
        help="Nucleus sampling top-p used when --temperature > 0 (R6 uses 0.95).",
    )
    parser.add_argument(
        "--presence-penalty",
        type=float,
        default=0.0,
        help="Additive presence penalty for generated tokens when --temperature > 0 (R6 uses 1.5).",
    )
    parser.add_argument(
        "--lam-utility", type=float, default=0.05, help="Utility token penalty lambda (U_0.05)."
    )
    parser.add_argument(
        "--norm-tokens", type=float, default=250.0, help="Utility normalization token denominator."
    )
    parser.add_argument(
        "--reg-c", type=float, default=1.0, help="Inverse L2 regularization C for Gate-2 LogReg."
    )
    parser.add_argument("--tau-min", type=float, default=0.15, help="Minimum tau_prob search grid.")
    parser.add_argument("--tau-max", type=float, default=0.85, help="Maximum tau_prob search grid.")
    parser.add_argument("--tau-steps", type=int, default=29, help="Number of tau_prob grid points.")
    parser.add_argument("--run-id", type=str, default="", help="Optional run ID for step ledger checkpoints.")
    parser.add_argument("--exp-log", type=str, default="", help="Markdown ledger path for per-step updates.")
    parser.add_argument("--timings-file", type=str, default="", help="Optional timings JSONL path.")
    parser.add_argument("--log-file", type=str, default="", help="Optional raw log file path.")
    parser.add_argument("--params-json", type=str, default="", help="Optional global params JSON or @path.")
    parser.add_argument("--git-push", action="store_true", help="Commit & push --exp-log after each step.")
    parser.add_argument("--git-branch", type=str, default="", help="Target branch for --git-push.")
    parser.add_argument(
        "--step-checkpoint-every",
        type=int,
        default=0,
        help="Checkpoint eval_450 progress into ledger every N newly computed items (0 disables mid-split push).",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Load Hugging Face models strictly from local cache without network lookups.",
    )
    parser.add_argument(
        "--shard-idx",
        type=int,
        default=0,
        help="0-based worker shard index when splitting a single model across GPUs.",
    )
    parser.add_argument(
        "--num-shards",
        type=int,
        default=1,
        help="Total number of data-parallel shards for a single model (1 disables sharding).",
    )
    parser.add_argument(
        "--merge-shards",
        action="store_true",
        help="Merge out_dir/shards/shard_* caches into canonical JSONL files before finalizing summaries.",
    )
    parser.add_argument(
        "--keep-shards",
        action="store_true",
        help="Retain out_dir/shards after --merge-shards completes (default removes temp shards).",
    )
    parser.add_argument(
        "--stage2-bridge",
        type=str,
        choices=["classic", "solve_first"],
        default="classic",
        help="Stage-2 close bridge for truncated <think> runs ('classic' preserves v0.5.7 caches; 'solve_first' adds a Turn-2 reasoning instruction).",
    )
    parser.add_argument(
        "--reasoning-effort",
        type=str,
        choices=["low", "high", "xhigh"],
        default=None,
        help="Optional Qwen4 reasoning_effort level for thinking prompts ('low', 'high', or 'xhigh'; default uses model template default).",
    )
    parser.add_argument(
        "--device-map",
        type=str,
        default=None,
        help="Optional HF accelerate device_map (e.g., 'auto') for multi-GPU / large MoE checkpoints such as Qwen/Qwen4-35B-A3B.",
    )
    parser.add_argument(
        "--offload-ple-cpu",
        action="store_true",
        help="Pin Qwen4's 20.5B Per-Layer N-gram Embedding (PLE) table to host CPU RAM while running MoE layers on CUDA GPU(s).",
    )
    parser.add_argument(
        "--vllm-urls",
        type=str,
        default=None,
        help="Comma-separated OpenAI-compatible vLLM/SGLang server URLs (e.g., http://127.0.0.1:8100,http://127.0.0.1:8101; pass 'none' to disable env fallback).",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=0,
        help="Client-side ThreadPoolExecutor worker count for vLLM/SGLang continuous batching (0 = auto 16*replicas).",
    )
    parser.add_argument(
        "--check-fully-cached",
        action="store_true",
        help="Exit 0 immediately if all required canonical/shard caches exist for this model, else exit 1.",
    )
    args = parser.parse_args()

    if args.num_shards < 1:
        parser.error("--num-shards must be >= 1")
    if not (0 <= args.shard_idx < args.num_shards):
        parser.error(f"--shard-idx ({args.shard_idx}) must satisfy 0 <= shard_idx < num_shards ({args.num_shards})")

    data_dir = pathlib.Path(args.data_dir)
    verify_manifest_integrity(data_dir)

    tag = args.model.replace("/", "__")
    # Isolate Contingency R6 sampled runs into their own folder so greedy primary caches stay untouched.
    if args.temperature > 0.0:
        tag = f"{tag}__T{args.temperature:g}_tp{args.top_p:g}_pp{args.presence_penalty:g}_s{args.seed}"
    out_dir = pathlib.Path(args.out_dir) / tag

    if args.check_fully_cached:
        if not out_dir.is_dir():
            sys.exit(1)
        seed_items = _load_jsonl(data_dir / "seed_60.jsonl")
        dev_items = _load_jsonl(data_dir / "dev_60.jsonl")
        eval_items = _load_jsonl(data_dir / "eval_450.jsonl")
        diag_file = "ifeval_diag_341_strict.jsonl" if args.strict_diag else "ifeval_diag_491.jsonl"
        diag_items = _load_jsonl(data_dir / diag_file)
        ok = _is_model_fully_cached(
            out_dir,
            seed_items,
            dev_items,
            eval_items,
            diag_items,
            calibrate_only=args.calibrate_only,
            include_b512=args.include_b512,
            include_shards=True,
        )
        sys.exit(0 if ok else 1)

    out_dir.mkdir(parents=True, exist_ok=True)

    seed_items = _load_jsonl(data_dir / "seed_60.jsonl")
    dev_items = _load_jsonl(data_dir / "dev_60.jsonl")
    eval_items = _load_jsonl(data_dir / "eval_450.jsonl")
    diag_tag = "strict341" if args.strict_diag else "diag491"
    diag_file = "ifeval_diag_341_strict.jsonl" if args.strict_diag else "ifeval_diag_491.jsonl"
    diag_items = _load_jsonl(data_dir / diag_file)

    shard_mode = args.num_shards > 1 and not args.merge_shards
    if args.merge_shards:
        merged_stats = merge_shard_caches(out_dir, seed_items, dev_items, eval_items, diag_items)
        if merged_stats:
            print(f"[merge] Merged shards into {out_dir}: {merged_stats}", flush=True)

    t_run_start = time.perf_counter()
    eff_vllm_urls = (
        []
        if args.mock
        else (
            parse_vllm_urls(None)
            if args.vllm_urls is None
            else parse_vllm_urls(args.vllm_urls, allow_env_fallback=False)
        )
    )
    eff_concurrency = (
        default_vllm_concurrency(eff_vllm_urls, int(args.concurrency))
        if eff_vllm_urls
        else max(1, int(args.concurrency))
    )
    resolved_runtime = (
        ("mock", "mock")
        if args.mock
        else (
            (f"vllm({len(eff_vllm_urls)}x,c={eff_concurrency})", "server")
            if eff_vllm_urls
            else resolve_device_and_dtype(device_arg=args.device, dtype_arg=args.dtype)
        )
    )
    prov = get_version_provenance(ROOT)
    training_params = {
        "code_version": prov["code_version"],
        "git_rev": prov["git_rev"],
        "run_id": args.run_id,
        "model": args.model,
        "diag_pool": diag_tag,
        "backend": "vllm" if eff_vllm_urls else ("mock" if args.mock else "hf"),
        "device": str(resolved_runtime[0]),
        "dtype": str(resolved_runtime[1]),
        "seed": int(args.seed),
        "do_sample": bool(args.temperature > 0.0),
        "temperature": float(args.temperature),
        "top_p": float(args.top_p),
        "presence_penalty": float(args.presence_penalty),
        "lam_utility": float(args.lam_utility),
        "norm_tokens": float(args.norm_tokens),
        "logreg_C": float(args.reg_c),
        "class_weight": "balanced",
        "tau_grid": [float(args.tau_min), float(args.tau_max), int(args.tau_steps)],
        "gate2_probe_tokens": 32,
        "tiered_budgets": [64, 128, 250] + ([512] if args.include_b512 else []),
        "include_b512": bool(args.include_b512),
        "stage2_bridge": str(args.stage2_bridge),
        "reasoning_effort": args.reasoning_effort,
        "b0_max_new_tokens": 1024,
        "b1b_max_new_tokens": 2048,
    }
    shard_banner = f" | shard={args.shard_idx}/{args.num_shards}" if shard_mode else ""
    print(
        banner(
            f"RUN MATRIX: {args.model} | diag_pool={diag_tag} ({len(diag_items)}) | "
            f"device={resolved_runtime[0]} | dtype={resolved_runtime[1]} | v{prov['code_version']}{shard_banner}",
            "cyan",
        ),
        flush=True,
    )
    print(
        f"[version] code_version={prov['code_version']} git_rev={prov['git_rev']} run_id={args.run_id or 'none'}",
        flush=True,
    )
    print(
        f"[params] seed={training_params['seed']} do_sample={training_params['do_sample']} "
        f"T={training_params['temperature']} top_p={training_params['top_p']} "
        f"pp={training_params['presence_penalty']} lam={training_params['lam_utility']} "
        f"norm={training_params['norm_tokens']:.0f} C={training_params['logreg_C']} "
        f"tau_grid={training_params['tau_grid']} budgets={training_params['tiered_budgets']}",
        flush=True,
    )

    if (
        not shard_mode
        and not args.mock
        and _is_model_fully_cached(
            out_dir,
            seed_items,
            dev_items,
            eval_items,
            diag_items,
            calibrate_only=args.calibrate_only,
            include_b512=args.include_b512,
        )
    ):
        print("[cache] All items cached; finalizing summaries on tokenizer-only path.", flush=True)
        engine = _TokenizerOnlyEngine(args.model, local_files_only=args.offline)
    else:
        engine = _build_engine(
            args.model,
            device_arg=args.device,
            use_mock=args.mock,
            dtype_arg=args.dtype,
            temperature=args.temperature,
            top_p=args.top_p,
            presence_penalty=args.presence_penalty,
            sampling_seed=args.seed,
            local_files_only=args.offline,
            stage2_bridge=args.stage2_bridge,
            reasoning_effort=args.reasoning_effort,
            device_map=args.device_map,
            offload_ple_cpu=bool(args.offload_ple_cpu),
            vllm_urls=eff_vllm_urls,
        )

    if shard_mode:
        shard_dir = out_dir / "shards" / f"shard_{args.shard_idx}_of_{args.num_shards}"
        shard_dir.mkdir(parents=True, exist_ok=True)
        cache_split_primitives(
            engine,
            seed_items[args.shard_idx :: args.num_shards],
            shard_dir / "seed_60_cache.jsonl",
            False,
            True,
            calib_seed_only=True,
            extra_existing=_load_uid_map(out_dir / "seed_60_cache.jsonl"),
            concurrency=eff_concurrency,
        )
        cache_split_primitives(
            engine,
            dev_items[args.shard_idx :: args.num_shards],
            shard_dir / "dev_60_cache.jsonl",
            False,
            True,
            extra_existing=_load_uid_map(out_dir / "dev_60_cache.jsonl"),
            concurrency=eff_concurrency,
        )
        if args.calibrate_only:
            print(
                banner(
                    f"COMPLETED CALIBRATION SHARD {args.shard_idx}/{args.num_shards}: {args.model}",
                    "green",
                ),
                flush=True,
            )
            return
        cache_split_primitives(
            engine,
            eval_items[args.shard_idx :: args.num_shards],
            shard_dir / "eval_450_cache.jsonl",
            True,
            True,
            include_b512=args.include_b512,
            extra_existing=_load_uid_map(out_dir / "eval_450_cache.jsonl"),
            concurrency=eff_concurrency,
        )
        gsm_seed = [x for x in seed_items if x["dataset"] == "gsm8k"]
        run_section6_diagnostics(
            engine,
            diag_items[args.shard_idx :: args.num_shards],
            gsm_seed,
            out_dir,
            mode_cb=None,
            shard_dir=shard_dir,
            concurrency=eff_concurrency,
        )
        shard_sec = round(time.perf_counter() - t_run_start, 2)
        print(
            banner(
                f"COMPLETED SHARD {args.shard_idx}/{args.num_shards}: {args.model} ({diag_tag}) "
                f"in {shard_sec:.1f}s -> {shard_dir}",
                "green",
            ),
            flush=True,
        )
        return

    t_calib_start = time.perf_counter()
    seed_rows = cache_split_primitives(
        engine,
        seed_items,
        out_dir / "seed_60_cache.jsonl",
        False,
        True,
        calib_seed_only=True,
        concurrency=eff_concurrency,
    )
    dev_rows = cache_split_primitives(
        engine,
        dev_items,
        out_dir / "dev_60_cache.jsonl",
        False,
        True,
        concurrency=eff_concurrency,
    )
    for r in seed_rows + dev_rows:
        r["g1"] = run_gate1_lexical(r["item"]["prompt"])

    calibrator = CBARRCalibrator(
        lam_utility=args.lam_utility,
        norm_tokens=args.norm_tokens,
        seed=args.seed,
        reg_c=args.reg_c,
        tau_min=args.tau_min,
        tau_max=args.tau_max,
        tau_steps=args.tau_steps,
    )
    params = calibrator.fit(seed_rows, dev_rows)
    t_calib_sec = round(time.perf_counter() - t_calib_start, 2)
    calib_summary = _build_calibration_summary(
        args.model,
        seed_rows,
        dev_rows,
        params,
        tau_sweep=calibrator.last_tau_sweep_,
        lam_utility=args.lam_utility,
        norm_tokens=args.norm_tokens,
    )
    calib_summary["wall_time_sec"] = t_calib_sec
    calib_summary["runtime"] = {"device": str(resolved_runtime[0]), "dtype": str(resolved_runtime[1])}
    calib_summary["code_version"] = prov["code_version"]
    calib_summary["git_rev"] = prov["git_rev"]
    calib_summary["run_id"] = args.run_id
    calib_summary["training_params"] = training_params
    calib_path = out_dir / "calibration_summary.json"
    calib_path.write_text(json.dumps(calib_summary, indent=2) + "\n", encoding="utf-8")
    _print_calibration_report(calib_summary)
    _emit_step_checkpoint(args, f"Calibration: {args.model}", time.perf_counter() - t_run_start)

    if not calib_summary["contingency_r1_ok"]:
        print(
            hl(
                f"[WARN] Contingency R1 check: dev escalation rate={params.m2_escalation_rate_dev:.3f} "
                f"(outside [0.20, 0.85]), tau_prob={params.tau_prob:.3f}.",
                "yellow",
            )
        )
    if args.calibrate_only:
        if args.merge_shards and not args.keep_shards and (out_dir / "shards").is_dir():
            shutil.rmtree(out_dir / "shards", ignore_errors=True)
        print(
            hl(f"Saved calibration summary for {args.model} to {calib_path} ({t_calib_sec:.1f}s)", "green")
        )
        print(json.dumps(calib_summary["calibrated_params"], indent=2))
        return

    progress_ckpt_path = out_dir / "progress_checkpoint.json"

    def _on_eval_progress(done_cnt: int, total_cnt: int, m_line: str, s_line: str) -> None:
        progress_ckpt_path.write_text(
            json.dumps(
                {
                    "model": args.model,
                    "diag_pool": diag_tag,
                    "split": "eval_450",
                    "done": done_cnt,
                    "total": total_cnt,
                    "metrics": m_line,
                    "slices": s_line,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        _emit_step_checkpoint(
            args,
            f"Eval-450 progress ({done_cnt}/{total_cnt}): {args.model}",
            time.perf_counter() - t_run_start,
            note=f"{args.model} eval_450 {done_cnt}/{total_cnt}: {m_line}",
        )

    t_eval_start = time.perf_counter()
    eval_rows = cache_split_primitives(
        engine,
        eval_items,
        out_dir / "eval_450_cache.jsonl",
        True,
        True,
        include_b512=args.include_b512,
        checkpoint_every=args.step_checkpoint_every,
        checkpoint_cb=_on_eval_progress if (args.exp_log or args.run_id) else None,
        concurrency=eff_concurrency,
    )
    if progress_ckpt_path.exists():
        progress_ckpt_path.unlink()
    t_eval_sec = round(time.perf_counter() - t_eval_start, 2)
    rng_b2b = np.random.default_rng(args.seed)

    variant_names = (
        "B0",
        "B1a",
        "B1b",
        "B2a",
        "B2b",
        "M1a",
        "M1b",
        "M1c",
        "M2_B64",
        "M2_B128",
        "M2_B256",
        "M2_Pre",
        "M2",
    )
    per_system_runs: dict[str, list[dict[str, Any]]] = {k: [] for k in variant_names}

    for row in eval_rows:
        resolved = resolve_all_variants_for_item(
            row, params, rng_b2b, target_esc_prob=params.m2_escalation_rate_dev
        )
        for k in variant_names:
            per_system_runs[k].append(resolved[k])

    tables: dict[str, Any] = {
        k: evaluate_system_table(
            eval_items,
            per_system_runs[k],
            lam_utility=args.lam_utility,
            norm_tokens=args.norm_tokens,
        )
        for k in variant_names
    }

    comp_keys = [k for k in variant_names if k != "B1b"]
    raw_p = [
        exact_and_midp_mcnemar(tables["B1b"]["z_vec"], tables[k]["z_vec"])["p_exact"]
        for k in comp_keys
    ]
    adj_p = holm_bonferroni(raw_p)
    for k, p_adj in zip(comp_keys, adj_p):
        tables[k]["p_holm_vs_b1b"] = p_adj

    print(banner(f"EVAL-450 BENCHMARK RESULTS: {args.model} ({len(eval_rows)} items, {t_eval_sec:.1f}s)", "cyan"), flush=True)
    for k in ("B0", "B1a", "B1b", "B2a", "M1c", "M2_Pre", "M2"):
        t = tables[k]
        ip = 100.0 * float(t["slice_acc"].get("ifeval_precision", 0.0))
        p_s = f" p={t['p_holm_vs_b1b']:.3g}" if k != "B1b" else ""
        row_txt = (
            f"  {k:7s}: Macro={100*t['macro_acc']:.1f}% | Prec={ip:.1f}% | "
            f"OAA_250={100*t['oaa_250']:.1f}% | U_0.05={100*t['u_005']:.1f}% | "
            f"Tok={t['mean_t_tot']:.0f} calls={t['mean_calls']:.2f}{p_s}"
        )
        print(hl(row_txt, "green") if k == "M2" else (hl(row_txt, "bold") if k in ("B0", "B1b") else row_txt), flush=True)

    # Evaluate M2_B512 (R3) and M2_Prec separately under auxiliary_systems so auxiliary variants
    # never alter the 12-hypothesis Holm-Bonferroni FWER correction of the pre-registered table.
    aux_systems: dict[str, Any] = {}
    m2_prec_runs = [resolve_m2_prec_variant(r, params) for r in eval_rows]
    m2_prec_table = evaluate_system_table(
        eval_items,
        m2_prec_runs,
        lam_utility=args.lam_utility,
        norm_tokens=args.norm_tokens,
    )
    m2_prec_table["mcnemar_vs_b1b"] = exact_and_midp_mcnemar(
        tables["B1b"]["z_vec"], m2_prec_table["z_vec"]
    )
    m2_prec_table["mcnemar_vs_b0"] = exact_and_midp_mcnemar(
        tables["B0"]["z_vec"], m2_prec_table["z_vec"]
    )
    aux_systems["M2_Prec"] = {
        mk: mv for mk, mv in m2_prec_table.items() if mk not in ("z_vec", "u_vec")
    }
    prec_ip = 100.0 * float(m2_prec_table["slice_acc"].get("ifeval_precision", 0.0))
    print(
        hl(
            f"  {'M2_Prec':7s}: Macro={100*m2_prec_table['macro_acc']:.1f}% | Prec={prec_ip:.1f}% | "
            f"OAA_250={100*m2_prec_table['oaa_250']:.1f}% | U_0.05={100*m2_prec_table['u_005']:.1f}% | "
            f"Tok={m2_prec_table['mean_t_tot']:.0f} calls={m2_prec_table['mean_calls']:.2f} "
            f"(aux, p_vs_B0={m2_prec_table['mcnemar_vs_b0']['p_exact']:.3g})",
            "cyan",
        ),
        flush=True,
    )
    if args.include_b512:
        m2_b512_runs = [_resolve_m2_b512(r, params) for r in eval_rows]
        m2_b512_table = evaluate_system_table(
            eval_items,
            m2_b512_runs,
            lam_utility=args.lam_utility,
            norm_tokens=args.norm_tokens,
        )
        m2_b512_table["mcnemar_vs_b1b"] = exact_and_midp_mcnemar(
            tables["B1b"]["z_vec"], m2_b512_table["z_vec"]
        )
        aux_systems["M2_B512"] = {
            mk: mv for mk, mv in m2_b512_table.items() if mk not in ("z_vec", "u_vec")
        }

    oracle_candidates = [
        per_system_runs["B0"],
        per_system_runs["B1b"],
        [r["m2_b64"] for r in eval_rows],
        [r["m2_b128"] for r in eval_rows],
        [r["m2_b256_direct"] for r in eval_rows],
    ]
    if args.include_b512:
        oracle_candidates.append([r["m2_b512"] for r in eval_rows])

    oracle_info = compute_4regime_and_oracle(
        eval_items,
        per_system_runs["B0"],
        per_system_runs["B1b"],
        oracle_candidates,
        lam_utility=args.lam_utility,
        norm_tokens=args.norm_tokens,
    )

    def _write_matrix_artifacts(
        status_tag: str, diag_payload: dict[str, Any], diag_sec_val: float
    ) -> None:
        total_now = round(time.perf_counter() - t_run_start, 2)
        report = {
            "model": args.model,
            "code_version": prov["code_version"],
            "git_rev": prov["git_rev"],
            "run_id": args.run_id,
            "diag_pool": diag_tag,
            "diag_n_items": len(diag_items),
            "status": status_tag,
            "runtime": {"device": str(resolved_runtime[0]), "dtype": str(resolved_runtime[1])},
            "training_params": training_params,
            "timing_sec": {
                "calibration": t_calib_sec,
                "eval_matrix": t_eval_sec,
                "section6_diagnostics": diag_sec_val,
                "total_wall": total_now,
            },
            "calibrated_params": params.__dict__,
            "systems": {
                k: {mk: mv for mk, mv in v.items() if mk not in ("z_vec", "u_vec")}
                for k, v in tables.items()
            },
            "auxiliary_systems": aux_systems,
            "oracle_and_4regime": {
                k: (
                    {mk: mv for mk, mv in v.items() if mk not in ("z_vec", "u_vec")}
                    if k == "oracle_summary"
                    else v
                )
                for k, v in oracle_info.items()
            },
            "section6_diagnostics": diag_payload,
        }
        # Write both pool-specific (non-clobbering) outputs and canonical latest aliases
        report_json = json.dumps(report, indent=2) + "\n"
        (out_dir / f"matrix_summary_{diag_tag}.json").write_text(report_json, encoding="utf-8")
        (out_dir / "matrix_summary.json").write_text(report_json, encoding="utf-8")

        tex_lines: list[str] = []
        for k in variant_names:
            sig = r"$^\dagger$" if tables[k].get("p_holm_vs_b1b", 1.0) < 0.05 else ""
            disp_k = "M2_B250" if k == "M2_B256" else k
            tex_lines.append(_format_latex_row(disp_k, tables[k], sig=sig))
        if "M2_Prec" in aux_systems:
            tex_lines.append(_format_latex_row(r"M2\_Prec (Aux.)", aux_systems["M2_Prec"]))
        if "M2_B512" in aux_systems:
            tex_lines.append(_format_latex_row(r"M2\_B512 (R3)", aux_systems["M2_B512"]))
        tex_lines.append(_format_latex_row(r"\textit{Oracle\_UB}", oracle_info["oracle_summary"]))
        tex_payload = "\n".join(tex_lines) + "\n"
        (out_dir / f"tables_rows_{diag_tag}.tex").write_text(tex_payload, encoding="utf-8")
        (out_dir / "tables_rows.tex").write_text(tex_payload, encoding="utf-8")

    # Persist & push full Eval-450 table immediately so long Section 6 runs never risk losing main results
    _write_matrix_artifacts("eval450_complete", {}, 0.0)
    _emit_step_checkpoint(args, f"Eval-450: {args.model} ({diag_tag})", time.perf_counter() - t_run_start)

    t_diag_start = time.perf_counter()
    gsm_seed = [x for x in seed_items if x["dataset"] == "gsm8k"]

    def _on_diag_mode_done(mode_name: str, partial_diag: dict[str, Any]) -> None:
        """Flushes cumulative Section 6 causal metrics and triggers a step ledger checkpoint after each control."""
        _write_matrix_artifacts(
            f"section6_{mode_name}",
            partial_diag,
            round(time.perf_counter() - t_diag_start, 2),
        )
        _emit_step_checkpoint(
            args,
            f"Section 6 ({mode_name}): {args.model} ({diag_tag})",
            time.perf_counter() - t_run_start,
        )

    diag_summary = run_section6_diagnostics(
        engine,
        diag_items,
        gsm_seed,
        out_dir,
        mode_cb=(
            None
            if isinstance(engine, _TokenizerOnlyEngine)
            else (_on_diag_mode_done if (args.exp_log or args.run_id) else None)
        ),
        concurrency=eff_concurrency,
    )
    t_diag_sec = round(time.perf_counter() - t_diag_start, 2)
    t_total_sec = round(time.perf_counter() - t_run_start, 2)
    _write_matrix_artifacts("completed", diag_summary, t_diag_sec)
    if args.merge_shards and not args.keep_shards and (out_dir / "shards").is_dir():
        shutil.rmtree(out_dir / "shards", ignore_errors=True)
    _emit_step_checkpoint(
        args,
        f"Section 6 & Matrix Complete: {args.model} ({diag_tag})",
        time.perf_counter() - t_run_start,
    )
    print(
        banner(
            f"COMPLETED MATRIX RUN: {args.model} ({diag_tag}) in {t_total_sec:.1f}s -> "
            f"{out_dir / f'matrix_summary_{diag_tag}.json'}",
            "green",
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
