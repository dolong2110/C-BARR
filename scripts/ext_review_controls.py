#!/usr/bin/env python3
"""GPU Review Control Suite (v0.9.22) for C-BARR external-review verification.

Implements the five GPU-backed controls requested by independent pre-submission
reviews, with multi-GPU sharding via ``scripts/gpu_pool.py``, atomic incremental
JSONL caching, CPU-only ``--resummarize-only`` support, and deterministic
``--mock`` offline testing:

  1. ``forced_close_b1b``       -- Forced-close B1b (B=2048 + P_TERM + </think>,
                                   no constraint anchor) on eval_450 and MATH-500.
  2. ``counterfactual_controls`` -- (a) Dense C-Close on Qwen3-4B / SmolLM3-3B;
                                   (b) Turn-2 placebo bridge (no c_anc) on E_hurt;
                                   (c) Collateral-harm audit on n=100 B1b-pass items;
                                   (d) Unconfounded Qwen4 30L-DeltaNet + 10L-QSA KV
                                       eviction without short-conv blending.
  3. ``surgery_retention``      -- Hybrid state surgery (Blend & Conv+KV across
                                   alpha in {0, 0.25, 0.5, 0.75, 1.0}) on n=100
                                   hard math items (GSM8K-Hard + MATH-500 L4-L5).
  4. ``strict341_alpha``        -- Zero-leakage alpha selection strictly on disjoint
                                   diag_341_strict and dev_60, evaluated out-of-sample
                                   on eval_450.
  5. ``official_sampling``      -- 3-seed official model-card sampling sweep
                                   (B0, B1b, B1b_ForcedClose, s1(250), M2, M2-Adapt).
"""

from __future__ import annotations

import argparse
import datetime as dt
import gzip
import hashlib
import json
import os
import pathlib
import re
import subprocess
import sys
import time
from typing import Any

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.ext_ifbench_ood import resolve_calibration_params
from scripts.ext_math500_eval import grade_math500_answer
from scripts.sync_results import model_slug
from scripts.versioning import get_version_provenance
from src.engine import INERTIA_MARKERS, P_TERM, is_qwen4_model, run_gate1_lexical
from src.graders import (
    grade_gsm8k,
    grade_ifeval_item,
    grade_item,
    has_4gram_repetition_loop,
    has_cot_spillover,
    strip_special_end_tokens,
)
from src.metrics import (
    compute_oaa_t,
    evaluate_system_table,
    exact_and_midp_mcnemar,
    wilson_ci,
)
from src.routers import score_gate2_probability, select_tiered_budget

ALL_CONTROLS: tuple[str, ...] = (
    "forced_close_b1b",
    "counterfactual_controls",
    "surgery_retention",
    "strict341_alpha",
    "official_sampling",
)

SLICE_ORDER: tuple[str, ...] = (
    "gsm8k_easy",
    "gsm8k_hard",
    "csqa",
    "ifeval_planning",
    "ifeval_precision",
    "ifeval_conflict",
)

ALPHAS_SWEEP: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)
PLACEBO_BRIDGE_INSTRUCTION = (
    "Now provide the complete final response to my first message above."
)


def official_sampling_profile(model_id: str) -> dict[str, Any]:
    """Returns each backbone's official model-card recommended sampling profile."""
    low = model_id.lower()
    if "qwen4" in low or "qwen3.5" in low:
        return {
            "profile_name": "qwen35_qwen4_official",
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 20,
            "presence_penalty": 1.5,
        }
    if "qwen3" in low or "nemotron" in low:
        return {
            "profile_name": "qwen3_nemotron_official",
            "temperature": 0.6,
            "top_p": 0.95,
            "top_k": 20,
            "presence_penalty": 0.0,
        }
    if "smollm3" in low:
        return {
            "profile_name": "smollm3_official",
            "temperature": 0.6,
            "top_p": 0.95,
            "top_k": 0,
            "presence_penalty": 0.0,
        }
    return {
        "profile_name": "default_sampling",
        "temperature": 0.6,
        "top_p": 0.95,
        "top_k": 20,
        "presence_penalty": 0.0,
    }


def is_hybrid_model(model_id: str) -> bool:
    low = model_id.lower()
    return ("qwen3.5" in low) or ("qwen4" in low) or ("nemotron" in low)


def _load_jsonl_maybe_gz(path: pathlib.Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if path.is_file() and path.stat().st_size > 0:
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if s:
                    rows.append(json.loads(s))
        return rows
    gz_path = path.with_name(f"{path.name}.gz")
    if gz_path.is_file() and gz_path.stat().st_size > 0:
        with gzip.open(gz_path, "rt", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if s:
                    rows.append(json.loads(s))
    return rows


def _append_jsonl_atomic(path: pathlib.Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        fh.flush()


def _write_json_atomic(path: pathlib.Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _mock_hash_bit(key: str, threshold: float = 0.5) -> int:
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    val = int.from_bytes(digest[:4], "little") / float(2**32)
    return 1 if val < threshold else 0


def _macro_acc_from_rows(rows: list[dict[str, Any]], z_vals: list[int]) -> tuple[float, dict[str, float]]:
    by_slice: dict[str, list[int]] = {s: [] for s in SLICE_ORDER}
    for r, z in zip(rows, z_vals):
        sl = str(r["item"]["slice"])
        if sl in by_slice:
            by_slice[sl].append(int(z))
    slice_acc = {s: (float(np.mean(v)) if v else 0.0) for s, v in by_slice.items()}
    present = [slice_acc[s] for s in SLICE_ORDER if by_slice[s]]
    macro = float(np.mean(present)) if present else 0.0
    return macro, slice_acc


def _parse_dtype(dtype_arg: str) -> Any:
    import torch

    low = dtype_arg.strip().lower()
    if low in ("bf16", "bfloat16"):
        return torch.bfloat16
    if low in ("fp16", "float16"):
        return torch.float16
    if low in ("fp32", "float32"):
        return torch.float32
    if torch.cuda.is_available():
        cc = torch.cuda.get_device_capability(0)
        return torch.bfloat16 if cc[0] >= 8 else torch.float16
    return torch.float32


def _build_live_engine(
    model_id: str,
    *,
    dtype_arg: str,
    offline: bool,
    temperature: float = 0.0,
    top_p: float = 1.0,
    top_k: int = 0,
    presence_penalty: float = 0.0,
    sampling_seed: int = 42,
) -> Any:
    import torch
    from src.engine import CBARRDualModeEngine

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = _parse_dtype(dtype_arg)
    return CBARRDualModeEngine(
        model_id=model_id,
        device=device,
        dtype=dtype,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        presence_penalty=presence_penalty,
        sampling_seed=sampling_seed,
        local_files_only=offline,
        device_map=None,
    )


def _resolve_eos_ids(model: Any, tok: Any) -> set[int]:
    eos_ids: set[int] = set()
    for candidate in (
        getattr(tok, "eos_token_id", None),
        getattr(getattr(model, "config", None), "eos_token_id", None),
        getattr(getattr(model, "generation_config", None), "eos_token_id", None),
    ):
        if isinstance(candidate, int):
            eos_ids.add(candidate)
        elif isinstance(candidate, (list, tuple, set)):
            eos_ids.update(int(x) for x in candidate if isinstance(x, int))
    return eos_ids


# =============================================================================
# Control 1: Forced-Close B1b (eval_450 + MATH-500)
# =============================================================================


def _forced_close_cache_key(split: str, uid: str) -> str:
    return f"{split}::{uid}"


def _collect_forced_close_tasks(model_dir: pathlib.Path) -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    eval_rows = _load_jsonl_maybe_gz(model_dir / "eval_450_cache.jsonl")
    for r in eval_rows:
        b1b = r.get("b1b") or {}
        if bool(b1b.get("think_exhausted", False)):
            item = r["item"]
            tasks.append(
                {
                    "key": _forced_close_cache_key("eval_450", str(item["uid"])),
                    "split": "eval_450",
                    "item": item,
                    "t_think": str(b1b.get("t_think", "")),
                    "b1b_T_think": int(b1b.get("T_think", b1b.get("T_total", 2048))),
                    "b1b_latency_ms": float(b1b.get("latency_ms", 0.0)),
                }
            )
    math_rows = _load_jsonl_maybe_gz(model_dir / "ext_math500_cache.jsonl")
    for r in math_rows:
        b1b = r.get("b1b") or {}
        exhausted = bool(b1b.get("think_exhausted", False)) or (
            bool(b1b.get("truncated", False)) and not str(b1b.get("a_final", "")).strip()
        )
        if exhausted:
            item = r["item"]
            tasks.append(
                {
                    "key": _forced_close_cache_key("math500", str(item["uid"])),
                    "split": "math500",
                    "item": item,
                    "t_think": str(b1b.get("t_think", "")),
                    "b1b_T_think": int(b1b.get("T_think", b1b.get("T_total", 2048))),
                    "b1b_latency_ms": float(b1b.get("latency_ms", 0.0)),
                }
            )
    return tasks


def _run_forced_close_item(
    task: dict[str, Any], engine: Any | None, *, mock: bool
) -> dict[str, Any]:
    item = task["item"]
    split = task["split"]
    uid = str(item["uid"])
    if mock:
        z = _mock_hash_bit(f"fc:{split}:{uid}", 0.58)
        t_inj = 12
        t_final = 96
        t_think = int(task["b1b_T_think"])
        return {
            "key": task["key"],
            "split": split,
            "uid": uid,
            "slice": item.get("slice", f"L{item.get('level', 0)}"),
            "a_final": f"Mock forced-close answer z={z}",
            "z": z,
            "T_think": t_think,
            "T_inj": t_inj,
            "T_final": t_final,
            "T_total": t_think + t_inj + t_final,
            "has_4gram_loop": False,
            "has_cot_spillover": False,
            "latency_ms": float(task["b1b_latency_ms"]) + 125.0,
        }

    assert engine is not None
    pref = engine.build_prompt_prefix(str(item["prompt"]), enable_thinking=True)
    close_block = f"{P_TERM}\n</think>\n"
    clamped = f"{pref}{task['t_think']}{close_block}"
    out = engine._decode_raw(clamped, max_new_tokens=1024, log_entropies=False)
    a_final = strip_special_end_tokens(out["raw_text"]).lstrip("\n").strip()
    t_inj = len(engine.tok.encode(close_block, add_special_tokens=False))
    t_final = int(out["total_gen_tokens"])
    t_think = int(task["b1b_T_think"])
    if split == "math500":
        gold = str(item.get("gold", item.get("answer", "")))
        z = 1 if grade_math500_answer(a_final, gold) else 0
    else:
        g = grade_item(item, a_final)
        z = int(g["z"])
    return {
        "key": task["key"],
        "split": split,
        "uid": uid,
        "slice": item.get("slice", f"L{item.get('level', 0)}"),
        "a_final": a_final,
        "z": z,
        "T_think": t_think,
        "T_inj": t_inj,
        "T_final": t_final,
        "T_total": t_think + t_inj + t_final,
        "has_4gram_loop": bool(has_4gram_repetition_loop(a_final)),
        "has_cot_spillover": bool(has_cot_spillover(a_final, truncated=True)),
        "latency_ms": float(task["b1b_latency_ms"]) + float(out["latency_ms"]),
    }


def _summarize_forced_close(
    model_id: str, model_dir: pathlib.Path, cache_path: pathlib.Path, summary_path: pathlib.Path
) -> dict[str, Any]:
    cache_rows = _load_jsonl_maybe_gz(cache_path)
    by_key = {str(r["key"]): r for r in cache_rows}

    out: dict[str, Any] = {
        "model": model_id,
        "control": "forced_close_b1b",
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "version": get_version_provenance(REPO_ROOT),
    }

    eval_rows = _load_jsonl_maybe_gz(model_dir / "eval_450_cache.jsonl")
    if eval_rows:
        z_b0: list[int] = []
        z_b1b: list[int] = []
        z_fc: list[int] = []
        t_fc: list[int] = []
        tdelib_fc: list[int] = []
        n_exh = 0
        n_fc_cached = 0
        for r in eval_rows:
            uid = str(r["item"]["uid"])
            b0 = r["b0"]
            b1b = r["b1b"]
            z_b0.append(int(b0["z"]))
            z_b1b.append(int(b1b["z"]))
            if bool(b1b.get("think_exhausted", False)):
                n_exh += 1
                fc = by_key.get(_forced_close_cache_key("eval_450", uid))
                if fc is not None:
                    n_fc_cached += 1
                    z_fc.append(int(fc["z"]))
                    t_fc.append(int(fc["T_total"]))
                    tdelib_fc.append(int(fc["T_think"]) + int(fc["T_inj"]))
                else:
                    z_fc.append(int(b1b["z"]))
                    t_fc.append(int(b1b["T_total"]))
                    tdelib_fc.append(int(b1b.get("T_think", b1b["T_total"])))
            else:
                z_fc.append(int(b1b["z"]))
                t_fc.append(int(b1b["T_total"]))
                tdelib_fc.append(int(b1b.get("T_think", 0)) + int(b1b.get("T_inj", 0)))

        macro_fc, slices_fc = _macro_acc_from_rows(eval_rows, z_fc)
        macro_b1b, _ = _macro_acc_from_rows(eval_rows, z_b1b)
        macro_b0, _ = _macro_acc_from_rows(eval_rows, z_b0)
        mean_tok_fc = float(np.mean(t_fc))
        u_005_fc = macro_fc - 0.05 * (mean_tok_fc / 250.0)
        out["eval_450"] = {
            "n_items": len(eval_rows),
            "n_b1b_exhausted": n_exh,
            "n_forced_closed_cached": n_fc_cached,
            "complete": n_fc_cached == n_exh,
            "b0_macro_acc": round(macro_b0, 6),
            "b1b_unclosed_macro_acc": round(macro_b1b, 6),
            "b1b_forced_close_macro_acc": round(macro_fc, 6),
            "delta_vs_b1b_pp": round(100.0 * (macro_fc - macro_b1b), 3),
            "delta_vs_b0_pp": round(100.0 * (macro_fc - macro_b0), 3),
            "b1b_forced_close_slice_acc": {k: round(v, 6) for k, v in slices_fc.items()},
            "b1b_forced_close_mean_t_tot": round(mean_tok_fc, 2),
            "b1b_forced_close_oaa_250": round(compute_oaa_t(z_fc, tdelib_fc, 250), 6),
            "b1b_forced_close_u_005": round(u_005_fc, 6),
            "mcnemar_fc_vs_b1b": exact_and_midp_mcnemar(z_b1b, z_fc),
            "mcnemar_fc_vs_b0": exact_and_midp_mcnemar(z_b0, z_fc),
        }

    math_rows = _load_jsonl_maybe_gz(model_dir / "ext_math500_cache.jsonl")
    if math_rows:
        z_b0_m: list[int] = []
        z_b1b_m: list[int] = []
        z_s1_m: list[int] = []
        z_fc_m: list[int] = []
        t_fc_m: list[int] = []
        by_lvl: dict[int, list[int]] = {lv: [] for lv in range(1, 6)}
        n_exh_m = 0
        n_fc_m = 0
        for r in math_rows:
            item = r["item"]
            uid = str(item["uid"])
            gold = str(item.get("gold", item.get("answer", "")))
            b0_a = str((r.get("b0") or {}).get("a_final", ""))
            b1b = r.get("b1b") or {}
            s1 = r.get("m2_b1024") or {}
            z_b0_i = 1 if grade_math500_answer(b0_a, gold) else 0
            z_b1b_i = 1 if grade_math500_answer(str(b1b.get("a_final", "")), gold) else 0
            z_s1_i = 1 if grade_math500_answer(str(s1.get("a_final", "")), gold) else 0
            exhausted = bool(b1b.get("think_exhausted", False)) or (
                bool(b1b.get("truncated", False)) and not str(b1b.get("a_final", "")).strip()
            )
            if exhausted:
                n_exh_m += 1
                fc = by_key.get(_forced_close_cache_key("math500", uid))
                if fc is not None:
                    n_fc_m += 1
                    z_fc_i = 1 if grade_math500_answer(str(fc.get("a_final", "")), gold) else 0
                    t_fc_m.append(int(fc["T_total"]))
                else:
                    z_fc_i = z_b1b_i
                    t_fc_m.append(int(b1b.get("T_total", 2048)))
            else:
                z_fc_i = z_b1b_i
                t_fc_m.append(int(b1b.get("T_total", 0)))
            z_b0_m.append(z_b0_i)
            z_b1b_m.append(z_b1b_i)
            z_s1_m.append(z_s1_i)
            z_fc_m.append(z_fc_i)
            lv = int(item.get("level", 0))
            if lv in by_lvl:
                by_lvl[lv].append(z_fc_i)

        out["math500"] = {
            "n_items": len(math_rows),
            "n_b1b_exhausted": n_exh_m,
            "n_forced_closed_cached": n_fc_m,
            "complete": n_fc_m == n_exh_m,
            "b0_acc": round(float(np.mean(z_b0_m)), 6),
            "b1b_unclosed_acc": round(float(np.mean(z_b1b_m)), 6),
            "s1_1024_acc": round(float(np.mean(z_s1_m)), 6),
            "b1b_forced_close_acc": round(float(np.mean(z_fc_m)), 6),
            "b1b_forced_close_mean_t_tot": round(float(np.mean(t_fc_m)), 2),
            "b1b_forced_close_by_level": {
                f"L{lv}": round(float(np.mean(vals)), 6) for lv, vals in by_lvl.items() if vals
            },
            "mcnemar_fc_vs_b1b": exact_and_midp_mcnemar(z_b1b_m, z_fc_m),
            "mcnemar_fc_vs_b0": exact_and_midp_mcnemar(z_b0_m, z_fc_m),
            "mcnemar_s1_1024_vs_fc": exact_and_midp_mcnemar(z_fc_m, z_s1_m),
        }

    _write_json_atomic(summary_path, out)
    return out


# =============================================================================
# Control 2: Counterfactual Controls (Dense C-Close, Placebo Bridge,
#            Collateral-Harm on n=100 B1b-Pass, Qwen4 KV-only No-Conv)
# =============================================================================


def _counterfactual_key(sub_exp: str, uid: str) -> str:
    return f"{sub_exp}::{uid}"


def _collect_counterfactual_tasks(
    model_id: str, model_dir: pathlib.Path, *, collateral_n: int = 100
) -> list[dict[str, Any]]:
    diag_rows = _load_jsonl_maybe_gz(model_dir / "diag_ehurt_cache.jsonl")
    if not diag_rows:
        return []
    ehurt_rows: list[dict[str, Any]] = []
    b1b_pass_rows: list[dict[str, Any]] = []
    for r in diag_rows:
        z_b0 = int((r.get("b0") or {}).get("z", 0))
        z_b1b = int((r.get("b1b") or {}).get("z", 0))
        if z_b0 == 1 and z_b1b == 0:
            ehurt_rows.append(r)
        if z_b1b == 1:
            b1b_pass_rows.append(r)

    ehurt_rows.sort(key=lambda x: str(x["item"]["uid"]))
    b1b_pass_rows.sort(key=lambda x: str(x["item"]["uid"]))
    b1b_pass_sel = b1b_pass_rows[:collateral_n]

    tasks: list[dict[str, Any]] = []
    hybrid = is_hybrid_model(model_id)

    # (2a) Dense C-Close on E_hurt (Qwen3-4B / SmolLM3-3B)
    if not hybrid:
        for r in ehurt_rows:
            uid = str(r["item"]["uid"])
            tasks.append(
                {
                    "key": _counterfactual_key("dense_c_close", uid),
                    "sub_exp": "dense_c_close",
                    "item": r["item"],
                    "t_think": str((r.get("b1b") or {}).get("t_think", "")),
                    "think_exhausted": bool((r.get("b1b") or {}).get("think_exhausted", False)),
                }
            )

    # (2b) Placebo Turn-2 Bridge (no c_anc) on E_hurt across all anchors
    for r in ehurt_rows:
        uid = str(r["item"]["uid"])
        tasks.append(
            {
                "key": _counterfactual_key("placebo_bridge", uid),
                "sub_exp": "placebo_bridge",
                "item": r["item"],
                "t_think": str((r.get("b1b") or {}).get("t_think", "")),
                "think_exhausted": bool((r.get("b1b") or {}).get("think_exhausted", False)),
            }
        )

    # (2c) Collateral-harm audit on n=100 B1b-passing IFEval items
    collateral_modes = ["collateral_c_close", "collateral_placebo", "collateral_c_post"]
    if hybrid:
        collateral_modes.append("collateral_conv_kv_075")
    for mode in collateral_modes:
        for r in b1b_pass_sel:
            uid = str(r["item"]["uid"])
            tasks.append(
                {
                    "key": _counterfactual_key(mode, uid),
                    "sub_exp": mode,
                    "item": r["item"],
                    "t_think": str((r.get("b1b") or {}).get("t_think", "")),
                    "think_exhausted": bool((r.get("b1b") or {}).get("think_exhausted", False)),
                }
            )

    # (2d) Unconfounded Qwen4 30L-DeltaNet + 10L-QSA KV eviction WITHOUT conv blending
    if is_qwen4_model(model_id):
        for r in ehurt_rows:
            uid = str(r["item"]["uid"])
            tasks.append(
                {
                    "key": _counterfactual_key("qwen4_kv_no_conv_075", uid),
                    "sub_exp": "qwen4_kv_no_conv_075",
                    "item": r["item"],
                    "t_think": str((r.get("b1b") or {}).get("t_think", "")),
                    "think_exhausted": bool((r.get("b1b") or {}).get("think_exhausted", False)),
                }
            )

    return tasks


def _run_counterfactual_item(
    task: dict[str, Any], engine: Any | None, eos_ids: set[int], *, model_id: str, mock: bool
) -> dict[str, Any]:
    item = task["item"]
    uid = str(item["uid"])
    sub = str(task["sub_exp"])
    if mock:
        base_p = 0.88 if sub.startswith("collateral_") else 0.55
        z = _mock_hash_bit(f"cf:{sub}:{uid}", base_p)
        return {
            "key": task["key"],
            "sub_exp": sub,
            "uid": uid,
            "think_exhausted": bool(task["think_exhausted"]),
            "a_final": f"Mock counterfactual {sub} z={z}",
            "z": z,
            "prompt_strict": bool(z),
            "gen_tokens": 64,
            "latency_ms": 50.0,
        }

    assert engine is not None
    prompt = str(item["prompt"])
    t_think = str(task["t_think"])
    if sub in ("dense_c_close", "collateral_c_close"):
        pref = engine.build_prompt_prefix(prompt, enable_thinking=True)
        clamped = f"{pref}{t_think}\n</think>\n"
        out = engine._decode_raw(clamped, max_new_tokens=1024, log_entropies=False)
        a_final = strip_special_end_tokens(out["raw_text"]).lstrip("\n").strip()
        gen_tok = int(out["total_gen_tokens"])
        lat_ms = float(out["latency_ms"])
    elif sub in ("placebo_bridge", "collateral_placebo"):
        pref = engine.build_prompt_prefix(prompt, enable_thinking=True)
        bridge = engine._render_turn2_user_bridge(PLACEBO_BRIDGE_INSTRUCTION)
        if bridge:
            clamped = f"{pref}{t_think}\n</think>{bridge}"
        else:
            clamped = f"{pref}{t_think}\n</think>\n[{PLACEBO_BRIDGE_INSTRUCTION}]\n"
        out = engine._decode_raw(clamped, max_new_tokens=1024, log_entropies=False)
        a_final = strip_special_end_tokens(out["raw_text"]).lstrip("\n").strip()
        gen_tok = int(out["total_gen_tokens"])
        lat_ms = float(out["latency_ms"])
    elif sub == "collateral_c_post":
        t0 = time.perf_counter()
        a_final = engine.run_diagnostic_control(prompt, t_think, [], mode="B2a_post_anchor")
        gen_tok = len(engine.tok.encode(a_final, add_special_tokens=False))
        lat_ms = (time.perf_counter() - t0) * 1000.0
    elif sub in ("collateral_conv_kv_075", "qwen4_kv_no_conv_075"):
        from scripts.ext_deltanet_blend import generate_with_blended_deltanet

        blend_conv = sub == "collateral_conv_kv_075"
        res = generate_with_blended_deltanet(
            engine.model,
            engine.tok,
            eos_ids,
            prompt,
            t_think,
            alpha=0.75,
            max_ans_tokens=1024,
            blend_conv=blend_conv,
            evict_think_kv=True,
            model_id=model_id,
        )
        a_final = strip_special_end_tokens(str(res["a_final"])).lstrip("\n").strip()
        gen_tok = int(res["gen_tokens"])
        lat_ms = float(res["total_latency_ms"])
    else:
        raise ValueError(f"Unknown counterfactual sub_exp: {sub}")

    g = grade_ifeval_item(item, a_final)
    z_val = int(g["prompt_strict"])
    return {
        "key": task["key"],
        "sub_exp": sub,
        "uid": uid,
        "think_exhausted": bool(task["think_exhausted"]),
        "a_final": a_final,
        "z": z_val,
        "prompt_strict": bool(z_val),
        "gen_tokens": gen_tok,
        "latency_ms": lat_ms,
    }


def _summarize_counterfactual(
    model_id: str, model_dir: pathlib.Path, cache_path: pathlib.Path, summary_path: pathlib.Path
) -> dict[str, Any]:
    rows = _load_jsonl_maybe_gz(cache_path)
    grouped: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        grouped.setdefault(str(r["sub_exp"]), []).append(r)

    # Load existing diag_controls_cache for paired comparison vs C-Post
    diag_ctrl = _load_jsonl_maybe_gz(model_dir / "diag_controls_cache.jsonl")
    cpost_by_uid: dict[str, int] = {}
    for r in diag_ctrl:
        uid = str(r["uid"])
        if str(r.get("mode", "")) == "B2a_post_anchor":
            g = r.get("grade") or {}
            cpost_by_uid[uid] = int(g.get("z", int(bool(g.get("prompt_strict", False)))))
            continue
        m_d = r.get("modes") or {}
        if "B2a_post_anchor" in m_d:
            g = (m_d["B2a_post_anchor"] or {}).get("grade") or {}
            cpost_by_uid[uid] = int(g.get("z", int(bool(g.get("prompt_strict", False)))))

    stats: dict[str, Any] = {}
    for sub, sub_rows in sorted(grouped.items()):
        sub_rows.sort(key=lambda x: str(x["uid"]))
        zs = [int(r["z"]) for r in sub_rows]
        n = len(zs)
        k = sum(zs)
        _, ci_lo, ci_hi = wilson_ci(k, n) if n else (0.0, 0.0, 0.0)
        entry: dict[str, Any] = {
            "n": n,
            "pass_count": k,
            "pass_rate": round(k / n, 6) if n else 0.0,
            "pass_rate_wilson_95ci": [round(ci_lo, 6), round(ci_hi, 6)],
        }
        if sub.startswith("collateral_"):
            broken = n - k
            _, b_lo, b_hi = wilson_ci(broken, n) if n else (0.0, 0.0, 0.0)
            entry["collateral_broken_count"] = broken
            entry["collateral_harm_rate"] = round(broken / n, 6) if n else 0.0
            entry["collateral_harm_wilson_95ci"] = [round(b_lo, 6), round(b_hi, 6)]
        else:
            nat_rows = [r for r in sub_rows if not bool(r.get("think_exhausted", False))]
            if nat_rows:
                nz = [int(r["z"]) for r in nat_rows]
                entry["naturally_closed_n"] = len(nz)
                entry["naturally_closed_pass_rate"] = round(sum(nz) / len(nz), 6)
            paired_uids = [str(r["uid"]) for r in sub_rows if str(r["uid"]) in cpost_by_uid]
            if paired_uids:
                z_sub_p = [
                    next(int(r["z"]) for r in sub_rows if str(r["uid"]) == u)
                    for u in paired_uids
                ]
                z_cp_p = [cpost_by_uid[u] for u in paired_uids]
                entry["mcnemar_c_post_vs_this"] = exact_and_midp_mcnemar(z_sub_p, z_cp_p)
        stats[sub] = entry

    out = {
        "model": model_id,
        "control": "counterfactual_controls",
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "version": get_version_provenance(REPO_ROOT),
        "sub_experiments": stats,
    }
    _write_json_atomic(summary_path, out)
    return out


# =============================================================================
# Control 3: State-Surgery Reasoning Retention (n=100 Hard Math)
# =============================================================================


def _retention_key(mode: str, alpha: float, uid: str) -> str:
    return f"{mode}::a={alpha:.2f}::{uid}"


def _collect_surgery_retention_tasks(
    model_id: str, model_dir: pathlib.Path, *, max_gsm: int = 50, max_math: int = 50
) -> list[dict[str, Any]]:
    if not is_hybrid_model(model_id):
        return []
    selected: list[dict[str, Any]] = []

    eval_rows = _load_jsonl_maybe_gz(model_dir / "eval_450_cache.jsonl")
    gsm_candidates: list[tuple[int, str, dict[str, Any], str, bool]] = []
    for r in eval_rows:
        item = r["item"]
        if str(item.get("slice")) != "gsm8k_hard":
            continue
        z_b0 = int((r.get("b0") or {}).get("z", 0))
        b1b = r.get("b1b") or {}
        m2_256 = r.get("m2_b256") or {}
        if int(b1b.get("z", 0)) == 1 and str(b1b.get("t_think", "")).strip():
            trace = str(b1b["t_think"])
            z_think = 1
        elif int(m2_256.get("z", 0)) == 1 and str(m2_256.get("t_think", "")).strip():
            trace = str(m2_256["t_think"])
            z_think = 1
        else:
            trace = str(b1b.get("t_think", "") or m2_256.get("t_think", ""))
            z_think = max(int(b1b.get("z", 0)), int(m2_256.get("z", 0)))
        if not trace.strip():
            continue
        helped = (z_think == 1) and (z_b0 == 0)
        priority = 0 if helped else (1 if z_think == 1 else 2)
        gsm_candidates.append((priority, str(item["uid"]), item, trace, helped))
    gsm_candidates.sort(key=lambda x: (x[0], x[1]))
    for _, uid, item, trace, helped in gsm_candidates[:max_gsm]:
        selected.append(
            {
                "source": "gsm8k_hard",
                "uid": uid,
                "item": item,
                "t_think": trace,
                "thinking_helped": helped,
            }
        )

    math_rows = _load_jsonl_maybe_gz(model_dir / "ext_math500_cache.jsonl")
    math_candidates: list[tuple[int, str, dict[str, Any], str, bool]] = []
    for r in math_rows:
        item = r["item"]
        if int(item.get("level", 0)) < 4:
            continue
        gold = str(item.get("gold", item.get("answer", "")))
        z_b0 = 1 if grade_math500_answer(str((r.get("b0") or {}).get("a_final", "")), gold) else 0
        s1 = r.get("m2_b1024") or {}
        b1b = r.get("b1b") or {}
        z_s1 = 1 if grade_math500_answer(str(s1.get("a_final", "")), gold) else 0
        z_b1b = 1 if grade_math500_answer(str(b1b.get("a_final", "")), gold) else 0
        if z_s1 == 1 and str(s1.get("t_think", "")).strip():
            trace = str(s1["t_think"])
            z_think = 1
        elif z_b1b == 1 and str(b1b.get("t_think", "")).strip():
            trace = str(b1b["t_think"])
            z_think = 1
        else:
            trace = str(s1.get("t_think", "") or b1b.get("t_think", ""))
            z_think = max(z_s1, z_b1b)
        if not trace.strip():
            continue
        helped = (z_think == 1) and (z_b0 == 0)
        priority = 0 if helped else (1 if z_think == 1 else 2)
        math_candidates.append((priority, str(item["uid"]), item, trace, helped))
    math_candidates.sort(key=lambda x: (x[0], x[1]))
    for _, uid, item, trace, helped in math_candidates[:max_math]:
        selected.append(
            {
                "source": "math500_l45",
                "uid": uid,
                "item": item,
                "t_think": trace,
                "thinking_helped": helped,
            }
        )

    tasks: list[dict[str, Any]] = []
    for mode in ("blend_only", "conv_kv"):
        for alpha in ALPHAS_SWEEP:
            for s in selected:
                tasks.append(
                    {
                        "key": _retention_key(mode, alpha, s["uid"]),
                        "mode": mode,
                        "alpha": float(alpha),
                        **s,
                    }
                )
    return tasks


def _run_surgery_retention_item(
    task: dict[str, Any], engine: Any | None, eos_ids: set[int], *, model_id: str, mock: bool
) -> dict[str, Any]:
    item = task["item"]
    uid = str(task["uid"])
    mode = str(task["mode"])
    alpha = float(task["alpha"])
    source = str(task["source"])
    if mock:
        # Simulate mild decay as alpha increases toward 1.0
        p = max(0.35, 0.85 - 0.30 * alpha - (0.05 if mode == "conv_kv" else 0.0))
        z = _mock_hash_bit(f"ret:{mode}:{alpha:.2f}:{uid}", p)
        return {
            "key": task["key"],
            "mode": mode,
            "alpha": alpha,
            "uid": uid,
            "source": source,
            "thinking_helped": bool(task["thinking_helped"]),
            "a_final": f"Mock math retention z={z}",
            "z": z,
            "gen_tokens": 96,
            "latency_ms": 80.0,
        }

    assert engine is not None
    from scripts.ext_deltanet_blend import generate_with_blended_deltanet

    is_conv_kv = mode == "conv_kv"
    res = generate_with_blended_deltanet(
        engine.model,
        engine.tok,
        eos_ids,
        str(item["prompt"]),
        str(task["t_think"]),
        alpha=alpha,
        max_ans_tokens=1024,
        blend_conv=is_conv_kv,
        evict_think_kv=is_conv_kv,
        model_id=model_id,
    )
    a_final = strip_special_end_tokens(str(res["a_final"])).lstrip("\n").strip()
    if source == "math500_l45":
        gold = str(item.get("gold", item.get("answer", "")))
        z = 1 if grade_math500_answer(a_final, gold) else 0
    else:
        z = int(grade_gsm8k(a_final, float(item["gold"])))
    return {
        "key": task["key"],
        "mode": mode,
        "alpha": alpha,
        "uid": uid,
        "source": source,
        "thinking_helped": bool(task["thinking_helped"]),
        "a_final": a_final,
        "z": z,
        "gen_tokens": int(res["gen_tokens"]),
        "latency_ms": float(res["total_latency_ms"]),
    }


def _summarize_surgery_retention(
    model_id: str, cache_path: pathlib.Path, summary_path: pathlib.Path
) -> dict[str, Any]:
    rows = _load_jsonl_maybe_gz(cache_path)
    grid: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for r in rows:
        m = str(r["mode"])
        ak = f"{float(r['alpha']):.2f}"
        grid.setdefault(m, {}).setdefault(ak, []).append(r)

    curves: dict[str, Any] = {}
    for mode, alpha_map in sorted(grid.items()):
        curves[mode] = {}
        base0 = {str(r["uid"]): int(r["z"]) for r in alpha_map.get("0.00", [])}
        base1 = {str(r["uid"]): int(r["z"]) for r in alpha_map.get("1.00", [])}
        for ak, a_rows in sorted(alpha_map.items()):
            a_rows.sort(key=lambda x: str(x["uid"]))
            zs = [int(r["z"]) for r in a_rows]
            helped_rows = [r for r in a_rows if bool(r.get("thinking_helped", False))]
            hz = [int(r["z"]) for r in helped_rows]
            entry: dict[str, Any] = {
                "n_all": len(zs),
                "acc_all": round(float(np.mean(zs)), 6) if zs else 0.0,
                "n_helped": len(hz),
                "acc_helped": round(float(np.mean(hz)), 6) if hz else 0.0,
            }
            p0_uids = [str(r["uid"]) for r in a_rows if str(r["uid"]) in base0]
            if p0_uids and ak != "0.00":
                z_cur = [next(int(r["z"]) for r in a_rows if str(r["uid"]) == u) for u in p0_uids]
                entry["mcnemar_vs_alpha0"] = exact_and_midp_mcnemar(
                    [base0[u] for u in p0_uids], z_cur
                )
            p1_uids = [str(r["uid"]) for r in a_rows if str(r["uid"]) in base1]
            if p1_uids and ak != "1.00":
                z_cur = [next(int(r["z"]) for r in a_rows if str(r["uid"]) == u) for u in p1_uids]
                entry["mcnemar_vs_alpha1"] = exact_and_midp_mcnemar(
                    [base1[u] for u in p1_uids], z_cur
                )
            curves[mode][ak] = entry

    out = {
        "model": model_id,
        "control": "surgery_retention",
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "version": get_version_provenance(REPO_ROOT),
        "curves": curves,
    }
    _write_json_atomic(summary_path, out)
    return out


# =============================================================================
# Control 4: Zero-Leakage alpha Selection (diag_341_strict + dev_60 -> eval_450)
# =============================================================================


def _strict_alpha_key(split: str, alpha: float, uid: str) -> str:
    return f"{split}::a={alpha:.2f}::{uid}"


def _collect_strict341_alpha_tasks(model_id: str, model_dir: pathlib.Path) -> list[dict[str, Any]]:
    if not is_hybrid_model(model_id):
        return []
    eval_rows = _load_jsonl_maybe_gz(model_dir / "eval_450_cache.jsonl")
    eval_uids = {str(r["item"]["uid"]) for r in eval_rows}

    # Pre-index existing diag_491 blend cache so we don't recompute strict341 items already cached
    existing_blend: set[tuple[str, str]] = set()
    for b in _load_jsonl_maybe_gz(model_dir / "ext_deltanet_blend_cache.jsonl"):
        if bool(b.get("blend_conv_state", False)) and bool(b.get("evict_think_kv", False)):
            existing_blend.add((f"{float(b['alpha']):.2f}", str(b["uid"])))

    tasks: list[dict[str, Any]] = []
    # (a) Disjoint diag_341_strict E_hurt sweep
    for r in _load_jsonl_maybe_gz(model_dir / "diag_ehurt_cache.jsonl"):
        uid = str(r["item"]["uid"])
        if uid in eval_uids:
            continue
        if int((r.get("b0") or {}).get("z", 0)) == 1 and int((r.get("b1b") or {}).get("z", 0)) == 0:
            for alpha in ALPHAS_SWEEP:
                if (f"{alpha:.2f}", uid) in existing_blend:
                    continue
                tasks.append(
                    {
                        "key": _strict_alpha_key("strict341_ehurt", alpha, uid),
                        "split": "strict341_ehurt",
                        "alpha": float(alpha),
                        "item": r["item"],
                        "t_think": str((r.get("b1b") or {}).get("t_think", "")),
                    }
                )

    # (b) Disjoint dev_60 IFEval online zero-token sweep
    dev_rows = _load_jsonl_maybe_gz(model_dir / "dev_60_cache.jsonl")
    for r in dev_rows:
        item = r["item"]
        if not str(item.get("slice", "")).startswith("ifeval"):
            continue
        uid = str(item["uid"])
        for alpha in ALPHAS_SWEEP:
            tasks.append(
                {
                    "key": _strict_alpha_key("dev60_ifeval", alpha, uid),
                    "split": "dev60_ifeval",
                    "alpha": float(alpha),
                    "item": item,
                    "t_think": "",
                }
            )
    return tasks


def _run_strict341_alpha_item(
    task: dict[str, Any], engine: Any | None, eos_ids: set[int], *, model_id: str, mock: bool
) -> dict[str, Any]:
    item = task["item"]
    uid = str(item["uid"])
    split = str(task["split"])
    alpha = float(task["alpha"])
    if mock:
        p = 0.55 + 0.30 * alpha
        z = _mock_hash_bit(f"s341:{split}:{alpha:.2f}:{uid}", min(0.95, p))
        return {
            "key": task["key"],
            "split": split,
            "alpha": alpha,
            "uid": uid,
            "a_final": f"Mock strict341 alpha={alpha} z={z}",
            "z": z,
            "latency_ms": 60.0,
        }

    assert engine is not None
    from scripts.ext_deltanet_blend import (
        generate_end_to_end_zerotok,
        generate_with_blended_deltanet,
    )

    if split == "strict341_ehurt":
        res = generate_with_blended_deltanet(
            engine.model,
            engine.tok,
            eos_ids,
            str(item["prompt"]),
            str(task["t_think"]),
            alpha=alpha,
            max_ans_tokens=1024,
            blend_conv=True,
            evict_think_kv=True,
            model_id=model_id,
        )
        a_final = strip_special_end_tokens(str(res["a_final"])).lstrip("\n").strip()
        lat_ms = float(res["total_latency_ms"])
    else:
        res = generate_end_to_end_zerotok(
            engine.model,
            engine.tok,
            eos_ids,
            str(item["prompt"]),
            budget_b=128,
            alpha=alpha,
            max_ans_tokens=1024,
            blend_conv=True,
            evict_think_kv=True,
            model_id=model_id,
        )
        a_final = strip_special_end_tokens(str(res["a_final"])).lstrip("\n").strip()
        lat_ms = float(res["latency_ms"])

    g = grade_ifeval_item(item, a_final)
    return {
        "key": task["key"],
        "split": split,
        "alpha": alpha,
        "uid": uid,
        "a_final": a_final,
        "z": int(g["prompt_strict"]),
        "latency_ms": lat_ms,
    }


def _summarize_strict341_alpha(
    model_id: str, model_dir: pathlib.Path, cache_path: pathlib.Path, summary_path: pathlib.Path
) -> dict[str, Any]:
    eval_uids = {str(r["item"]["uid"]) for r in _load_jsonl_maybe_gz(model_dir / "eval_450_cache.jsonl")}
    rows = _load_jsonl_maybe_gz(cache_path)

    strict_by_a: dict[str, dict[str, int]] = {f"{a:.2f}": {} for a in ALPHAS_SWEEP}
    dev_by_a: dict[str, dict[str, int]] = {f"{a:.2f}": {} for a in ALPHAS_SWEEP}

    # Include already-cached Conv+KV entries strictly disjoint from eval_450
    for b in _load_jsonl_maybe_gz(model_dir / "ext_deltanet_blend_cache.jsonl"):
        uid = str(b["uid"])
        if uid in eval_uids:
            continue
        if bool(b.get("blend_conv_state", False)) and bool(b.get("evict_think_kv", False)):
            ak = f"{float(b['alpha']):.2f}"
            if ak in strict_by_a:
                g = b.get("grade") or {}
                strict_by_a[ak][uid] = int(g.get("z", int(bool(g.get("prompt_strict", False)))))

    for r in rows:
        ak = f"{float(r['alpha']):.2f}"
        uid = str(r["uid"])
        if r["split"] == "strict341_ehurt" and ak in strict_by_a:
            strict_by_a[ak][uid] = int(r["z"])
        elif r["split"] == "dev60_ifeval" and ak in dev_by_a:
            dev_by_a[ak][uid] = int(r["z"])

    def _pick_best(bucket: dict[str, dict[str, int]]) -> tuple[float | None, dict[str, Any]]:
        curve: dict[str, Any] = {}
        best_a: float | None = None
        best_acc = -1.0
        for a in ALPHAS_SWEEP:
            ak = f"{a:.2f}"
            vals = list(bucket[ak].values())
            acc = float(np.mean(vals)) if vals else 0.0
            curve[ak] = {"n": len(vals), "pass_rate": round(acc, 6)}
            if vals and acc > best_acc + 1e-12:
                best_acc = acc
                best_a = a
        return best_a, curve

    alpha_strict, strict_curve = _pick_best(strict_by_a)
    alpha_dev, dev_curve = _pick_best(dev_by_a)

    # Check if out-of-sample eval_450 M2-Adapt+State / Conv+KV summaries exist for comparison
    adapt_summary_path = model_dir / "ext_m2_state_adaptive.json"
    blend_ckv_path = model_dir / "ext_deltanet_blend_conv_kv.json"
    cached_alpha: float | None = None
    if blend_ckv_path.is_file():
        bd = json.loads(blend_ckv_path.read_text(encoding="utf-8"))
        best_r = -1.0
        for ak, av in sorted((bd.get("alphas") or {}).items()):
            rec = float(av.get("overall_recovery_pct", -1.0))
            if rec > best_r + 1e-12:
                best_r = rec
                cached_alpha = float(av.get("alpha", ak))
    oos_eval = None
    if adapt_summary_path.is_file():
        ad = json.loads(adapt_summary_path.read_text(encoding="utf-8"))
        if cached_alpha is None and ad.get("selected_alpha") is not None:
            cached_alpha = float(ad["selected_alpha"])
        m2_state_sys = ad.get("systems", {}).get("M2_ZeroTok") or ad.get("systems", {}).get("M2_State") or {}
        oos_eval = {
            "cached_selected_alpha": cached_alpha,
            "m2_zerotok_macro_acc": m2_state_sys.get("macro_acc"),
            "m2_adapt_state_macro_acc": (ad.get("systems", {}).get("M2_Adapt_State") or {}).get(
                "macro_acc"
            ),
            "matches_strict341_alpha": (
                alpha_strict is not None
                and cached_alpha is not None
                and abs(cached_alpha - alpha_strict) < 1e-6
            ),
        }

    out = {
        "model": model_id,
        "control": "strict341_alpha",
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "version": get_version_provenance(REPO_ROOT),
        "selected_alpha_strict341_disjoint": alpha_strict,
        "strict341_disjoint_curve": strict_curve,
        "selected_alpha_dev60_ifeval": alpha_dev,
        "dev60_ifeval_curve": dev_curve,
        "oos_eval_450_check": oos_eval,
    }
    _write_json_atomic(summary_path, out)
    return out


# =============================================================================
# Control 5: Official Model-Card 3-Seed Sampling Sweep
# =============================================================================


def _sampling_key(seed: int, uid: str) -> str:
    return f"seed={seed}::{uid}"


def _collect_official_sampling_tasks(
    model_dir: pathlib.Path, *, seeds: list[int]
) -> list[dict[str, Any]]:
    eval_rows = _load_jsonl_maybe_gz(model_dir / "eval_450_cache.jsonl")
    if not eval_rows:
        data_p = REPO_ROOT / "data" / "eval_450.jsonl"
        eval_rows = [{"item": r} for r in _load_jsonl_maybe_gz(data_p)]
    tasks: list[dict[str, Any]] = []
    for seed in seeds:
        for r in eval_rows:
            item = r["item"]
            tasks.append(
                {
                    "key": _sampling_key(int(seed), str(item["uid"])),
                    "seed": int(seed),
                    "item": item,
                }
            )
    return tasks


def _run_official_sampling_item(
    task: dict[str, Any], engine: Any | None, params: Any, *, mock: bool
) -> dict[str, Any]:
    item = task["item"]
    uid = str(item["uid"])
    seed = int(task["seed"])
    prompt = str(item["prompt"])
    g1 = run_gate1_lexical(prompt)

    if mock:
        def _mk(sys_name: str, p: float, t_tot: int, t_delib: int, exh: bool = False) -> dict[str, Any]:
            z = _mock_hash_bit(f"os:{seed}:{sys_name}:{uid}", p)
            return {
                "z": z,
                "T_total": t_tot,
                "T_think": t_delib,
                "T_inj": 0,
                "T_probe": 0,
                "think_exhausted": exh,
                "has_4gram_loop": False,
                "a_final": f"mock {sys_name} z={z}",
            }

        return {
            "key": task["key"],
            "seed": seed,
            "uid": uid,
            "item": item,
            "b0": _mk("B0", 0.80, 260, 0),
            "b1b": _mk("B1b", 0.55, 1400, 1200, exh=True),
            "b1b_fc": _mk("B1b_FC", 0.78, 1510, 1212),
            "s1_250": _mk("s1_250", 0.81, 460, 250),
            "m2": _mk("M2", 0.83, 350, 90),
            "m2_adapt": _mk("M2_Adapt", 0.86, 480, 210),
        }

    assert engine is not None
    engine.sampling_seed = seed

    def _grade_pack(res: dict[str, Any]) -> dict[str, Any]:
        g = grade_item(item, str(res.get("a_final", "")))
        return {
            "z": int(g["z"]),
            "T_probe": int(res.get("T_probe", 0)),
            "T_think": int(res.get("T_think", 0)),
            "T_inj": int(res.get("T_inj", 0)),
            "T_final": int(res.get("T_final", 0)),
            "T_total": int(res.get("T_total", 0)),
            "calls": int(res.get("calls", 1)),
            "truncated": bool(res.get("truncated", False)),
            "think_exhausted": bool(res.get("think_exhausted", False)),
            "has_4gram_loop": bool(has_4gram_repetition_loop(str(res.get("t_think", "")) + " " + str(res.get("a_final", "")))),
            "latency_ms": float(res.get("latency_ms", 0.0)),
            "a_final": str(res.get("a_final", "")),
        }

    # 1. B0 (direct non-thinking)
    b0_raw = engine.run_direct_non_thinking(prompt, max_new_tokens=1024)
    b0 = _grade_pack(b0_raw)

    # 2. B1b (unclosed 2048) + B1b_ForcedClose (reusing Stage-1 trace!)
    s1_cache: dict[str, Any] = {}
    b1b_raw = engine.run_capped_think_and_anchor(
        prompt,
        budget_b=2048,
        anchor_clause="",
        max_ans_tokens=1024,
        allow_budget_force=False,
        out_s1_cache=s1_cache,
    )
    b1b = _grade_pack(b1b_raw)
    if b1b["think_exhausted"]:
        b1b_fc_raw = engine.run_capped_think_and_anchor(
            prompt,
            budget_b=2048,
            anchor_clause="",
            max_ans_tokens=1024,
            allow_budget_force=True,
            precomputed_b1b_s1=s1_cache,
        )
        b1b_fc = _grade_pack(b1b_fc_raw)
    else:
        b1b_fc = dict(b1b)

    # 3. s1(250) (always-think forced-close B=250, no reminder)
    s1_250_raw = engine.run_capped_think_and_anchor(
        prompt,
        budget_b=250,
        anchor_clause="",
        max_ans_tokens=1024,
        allow_budget_force=True,
        precomputed_b1b_s1=s1_cache,
    )
    s1_250 = _grade_pack(s1_250_raw)

    # 4. Core M2 & M2-Adapt using frozen Gate-1 + calibrated Gate-2
    probe = engine.run_gate2_fast_probe(prompt, g1=g1, probe_tokens=32)
    p_slow = float(score_gate2_probability(g1, probe, params))
    b_m2 = int(select_tiered_budget(prompt, g1, probe, float(params.tau_h_high)))
    anchor_str = g1.anchor_clause if (g1.phi_plan or g1.phi_prec) else ""

    if g1.phi_plan:
        m2_raw = engine.run_capped_think_and_anchor(
            prompt,
            budget_b=b_m2,
            anchor_clause=anchor_str,
            max_ans_tokens=1024,
            allow_budget_force=True,
            precomputed_b1b_s1=s1_cache,
        )
        m2 = _grade_pack(m2_raw)
    elif g1.phi_prec:
        m2 = dict(b0)
    elif p_slow >= float(params.tau_prob):
        slow_raw = engine.run_capped_think_and_anchor(
            prompt,
            budget_b=b_m2,
            anchor_clause="",
            max_ans_tokens=1024,
            allow_budget_force=True,
            precomputed_b1b_s1=s1_cache,
        )
        slow_raw["T_probe"] = int(probe.get("T_probe", 0))
        slow_raw["T_total"] = int(slow_raw["T_total"]) + int(probe.get("T_probe", 0))
        slow_raw["calls"] = 2
        m2 = _grade_pack(slow_raw)
    else:
        fast_raw = engine.complete_fast_probe(probe, max_ans_tokens=1024)
        m2 = _grade_pack(fast_raw)

    # M2-Adapt: tiered B in {128, 256, 512} on escalated / high-entropy items
    if g1.phi_prec and not g1.phi_plan:
        m2_adapt = dict(b0)
    elif g1.phi_plan or (p_slow >= float(params.tau_prob)):
        b_adapt = 512 if (not g1.phi_plan and float(probe.get("H_max", 0.0)) >= float(params.tau_h_high)) else (256 if not g1.phi_plan else b_m2)
        ad_raw = engine.run_capped_think_and_anchor(
            prompt,
            budget_b=b_adapt,
            anchor_clause=anchor_str,
            max_ans_tokens=1024,
            allow_budget_force=True,
            precomputed_b1b_s1=s1_cache,
        )
        if not g1.phi_plan:
            ad_raw["T_probe"] = int(probe.get("T_probe", 0))
            ad_raw["T_total"] = int(ad_raw["T_total"]) + int(probe.get("T_probe", 0))
            ad_raw["calls"] = 2
        m2_adapt = _grade_pack(ad_raw)
    else:
        m2_adapt = dict(m2)

    return {
        "key": task["key"],
        "seed": seed,
        "uid": uid,
        "item": item,
        "b0": b0,
        "b1b": b1b,
        "b1b_fc": b1b_fc,
        "s1_250": s1_250,
        "m2": m2,
        "m2_adapt": m2_adapt,
    }


def _summarize_official_sampling(
    model_id: str,
    profile: dict[str, Any],
    cache_path: pathlib.Path,
    summary_path: pathlib.Path,
) -> dict[str, Any]:
    rows = _load_jsonl_maybe_gz(cache_path)
    by_seed: dict[int, list[dict[str, Any]]] = {}
    for r in rows:
        by_seed.setdefault(int(r["seed"]), []).append(r)

    sys_keys = ("b0", "b1b", "b1b_fc", "s1_250", "m2", "m2_adapt")
    per_seed: dict[str, Any] = {}
    agg_lists: dict[str, dict[str, list[float]]] = {
        sk: {"macro_acc": [], "oaa_250": [], "u_005": [], "mean_t_tot": [], "loop_rate": [], "exh_rate": []}
        for sk in sys_keys
    }

    for seed, s_rows in sorted(by_seed.items()):
        s_rows.sort(key=lambda x: str(x["uid"]))
        seed_d: dict[str, Any] = {"n_items": len(s_rows), "systems": {}}
        for sk in sys_keys:
            zs = [int(r[sk]["z"]) for r in s_rows]
            t_tots = [int(r[sk]["T_total"]) for r in s_rows]
            t_delib = [
                int(r[sk].get("T_probe", 0)) + int(r[sk].get("T_think", 0)) + int(r[sk].get("T_inj", 0))
                for r in s_rows
            ]
            loops = [1 if bool(r[sk].get("has_4gram_loop", False)) else 0 for r in s_rows]
            exhs = [1 if bool(r[sk].get("think_exhausted", False)) else 0 for r in s_rows]
            macro, sl = _macro_acc_from_rows(s_rows, zs)
            oaa = compute_oaa_t(zs, t_delib, 250)
            mean_t = float(np.mean(t_tots))
            u005 = macro - 0.05 * (mean_t / 250.0)
            loop_r = float(np.mean(loops))
            exh_r = float(np.mean(exhs))
            seed_d["systems"][sk] = {
                "macro_acc": round(macro, 6),
                "oaa_250": round(oaa, 6),
                "u_005": round(u005, 6),
                "mean_t_tot": round(mean_t, 2),
                "loop_rate": round(loop_r, 6),
                "exhaustion_rate": round(exh_r, 6),
                "slice_acc": {k: round(v, 6) for k, v in sl.items()},
            }
            agg_lists[sk]["macro_acc"].append(macro)
            agg_lists[sk]["oaa_250"].append(oaa)
            agg_lists[sk]["u_005"].append(u005)
            agg_lists[sk]["mean_t_tot"].append(mean_t)
            agg_lists[sk]["loop_rate"].append(loop_r)
            agg_lists[sk]["exh_rate"].append(exh_r)
        per_seed[str(seed)] = seed_d

    aggregate: dict[str, Any] = {}
    for sk in sys_keys:
        aggregate[sk] = {}
        for mk, vals in agg_lists[sk].items():
            if vals:
                ddof = 1 if len(vals) > 1 else 0
                aggregate[sk][f"{mk}_mean"] = round(float(np.mean(vals)), 6)
                aggregate[sk][f"{mk}_sd"] = round(float(np.std(vals, ddof=ddof)), 6)
            else:
                aggregate[sk][f"{mk}_mean"] = 0.0
                aggregate[sk][f"{mk}_sd"] = 0.0

    out = {
        "model": model_id,
        "control": "official_sampling",
        "sampling_profile": profile,
        "seeds": sorted(by_seed.keys()),
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "version": get_version_provenance(REPO_ROOT),
        "per_seed": per_seed,
        "aggregate_mean_sd": aggregate,
    }
    _write_json_atomic(summary_path, out)
    return out


# =============================================================================
# Sharded Multi-GPU Execution & Coordinator
# =============================================================================


def _cache_and_summary_paths(model_dir: pathlib.Path, control: str) -> tuple[pathlib.Path, pathlib.Path]:
    mapping = {
        "forced_close_b1b": ("ext_review_forced_close_cache.jsonl", "ext_review_forced_close.json"),
        "counterfactual_controls": (
            "ext_review_counterfactual_cache.jsonl",
            "ext_review_counterfactual.json",
        ),
        "surgery_retention": (
            "ext_review_surgery_retention_cache.jsonl",
            "ext_review_surgery_retention.json",
        ),
        "strict341_alpha": (
            "ext_review_strict341_alpha_cache.jsonl",
            "ext_review_strict341_alpha.json",
        ),
        "official_sampling": (
            "ext_review_official_sampling_cache.jsonl",
            "ext_review_official_sampling.json",
        ),
    }
    c_name, s_name = mapping[control]
    return model_dir / c_name, model_dir / s_name


def _contiguous_slice(items: list[Any], shard_id: int, num_shards: int) -> list[Any]:
    if num_shards <= 1 or shard_id < 0:
        return items
    n = len(items)
    base, rem = divmod(n, num_shards)
    start = shard_id * base + min(shard_id, rem)
    end = start + base + (1 if shard_id < rem else 0)
    return items[start:end]


def _execute_single_control(
    control: str,
    args: argparse.Namespace,
    model_dir: pathlib.Path,
) -> dict[str, Any]:
    cache_path, summary_path = _cache_and_summary_paths(model_dir, control)
    profile = official_sampling_profile(args.model)
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    if args.resummarize_only:
        return _dispatch_summarize(control, args.model, model_dir, profile, cache_path, summary_path)

    # Build full task list
    if control == "forced_close_b1b":
        tasks = _collect_forced_close_tasks(model_dir)
    elif control == "counterfactual_controls":
        tasks = _collect_counterfactual_tasks(
            args.model, model_dir, collateral_n=int(args.collateral_n)
        )
    elif control == "surgery_retention":
        tasks = _collect_surgery_retention_tasks(
            args.model, model_dir, max_gsm=int(args.max_gsm), max_math=int(args.max_math)
        )
    elif control == "strict341_alpha":
        tasks = _collect_strict341_alpha_tasks(args.model, model_dir)
    elif control == "official_sampling":
        tasks = _collect_official_sampling_tasks(model_dir, seeds=seeds)
    else:
        raise ValueError(f"Unknown control: {control}")

    if args.limit > 0:
        tasks = tasks[: int(args.limit)]

    existing = {str(r["key"]) for r in _load_jsonl_maybe_gz(cache_path)}
    pending = [t for t in tasks if str(t["key"]) not in existing]

    print(
        f"[review_controls:{control}] model={args.model} | total={len(tasks)} "
        f"cached={len(tasks) - len(pending)} pending={len(pending)} "
        f"shard={args.shard_id}/{args.num_shards}"
    )

    if not pending:
        return _dispatch_summarize(control, args.model, model_dir, profile, cache_path, summary_path)

    # Coordinator multi-GPU fan-out when shard_id == -1 and not mock
    if args.shard_id < 0 and not args.mock and str(args.shards).strip() != "1":
        from scripts.gpu_pool import (
            prewarm_hf_hub_kernels,
            prewarm_hf_model_weights,
            select_worker_gpu_slots,
        )

        if not args.offline:
            prewarm_hf_model_weights(args.model)
            prewarm_hf_hub_kernels(args.model, offline=False)

        cand_ids = (
            [g.strip() for g in args.gpu_ids.split(",") if g.strip()]
            if args.gpu_ids.strip()
            else None
        )
        max_gpus = 8 if str(args.shards).strip() == "auto" else max(1, int(args.shards))
        slots = select_worker_gpu_slots(
            args.model,
            candidate_ids=cand_ids,
            workers_per_gpu="auto",
            max_gpus=max_gpus,
            stage="ext_controls",
        )
        if len(slots) > 1 and len(pending) > 1:
            n_sh = min(len(slots), len(pending))
            slots = slots[:n_sh]
            shard_dir = model_dir / "shards" / f"review_{control}"
            shard_dir.mkdir(parents=True, exist_ok=True)
            print(f"[review_controls:{control}] Launching {n_sh} GPU shard(s): {slots}")
            procs: list[tuple[int, pathlib.Path, pathlib.Path, subprocess.Popen[Any]]] = []
            for idx, slot in enumerate(slots):
                sh_cache = shard_dir / f"shard_{idx:02d}.jsonl"
                sh_log = shard_dir / f"shard_{idx:02d}.log"
                cmd = [
                    sys.executable,
                    str(pathlib.Path(__file__).resolve()),
                    "--control",
                    control,
                    "--model",
                    args.model,
                    "--out-dir",
                    args.out_dir,
                    "--dtype",
                    args.dtype,
                    "--shards",
                    "1",
                    "--shard-id",
                    str(idx),
                    "--num-shards",
                    str(n_sh),
                    "--shard-out",
                    str(sh_cache),
                    "--seeds",
                    args.seeds,
                    "--collateral-n",
                    str(args.collateral_n),
                    "--max-gsm",
                    str(args.max_gsm),
                    "--max-math",
                    str(args.max_math),
                    "--limit",
                    str(args.limit),
                    "--batch-size",
                    str(args.batch_size),
                    "--alpha-batch-size",
                    str(args.alpha_batch_size),
                ]
                if args.offline:
                    cmd.append("--offline")
                env = os.environ.copy()
                env["CUDA_VISIBLE_DEVICES"] = slot
                env["PYTHONUNBUFFERED"] = "1"
                log_fh = sh_log.open("w", encoding="utf-8")
                proc = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT, env=env)
                procs.append((idx, sh_cache, sh_log, proc))

            failures: list[int] = []
            for idx, sh_cache, sh_log, proc in procs:
                rc = proc.wait()
                if rc != 0:
                    failures.append(idx)
                    tail = sh_log.read_text(encoding="utf-8", errors="ignore").splitlines()[-20:]
                    print(f"[review_controls:{control}] Shard {idx} FAILED rc={rc}:")
                    for ln in tail:
                        print("  ", ln)
                # Always harvest completed lines from shard cache
                if sh_cache.is_file():
                    for r in _load_jsonl_maybe_gz(sh_cache):
                        k = str(r["key"])
                        if k not in existing:
                            _append_jsonl_atomic(cache_path, r)
                            existing.add(k)
            if failures:
                raise RuntimeError(
                    f"[review_controls:{control}] {len(failures)}/{n_sh} shard(s) failed: {failures}"
                )
            return _dispatch_summarize(
                control, args.model, model_dir, profile, cache_path, summary_path
            )

    # Worker / single-process execution
    my_tasks = (
        _contiguous_slice(pending, args.shard_id, args.num_shards)
        if args.shard_id >= 0
        else pending
    )
    out_jsonl = pathlib.Path(args.shard_out) if args.shard_out else cache_path
    local_done = {str(r["key"]) for r in _load_jsonl_maybe_gz(out_jsonl)}
    my_tasks = [t for t in my_tasks if str(t["key"]) not in local_done]

    engine = None
    eos_ids: set[int] = set()
    params = None
    if not args.mock and my_tasks:
        if control == "official_sampling":
            engine = _build_live_engine(
                args.model,
                dtype_arg=args.dtype,
                offline=args.offline,
                temperature=float(profile["temperature"]),
                top_p=float(profile["top_p"]),
                top_k=int(profile["top_k"]),
                presence_penalty=float(profile["presence_penalty"]),
                sampling_seed=seeds[0] if seeds else 42,
            )
            params, _ = resolve_calibration_params(
                args.model, pathlib.Path(args.out_dir), None, mock=bool(args.mock)
            )
        else:
            engine = _build_live_engine(
                args.model,
                dtype_arg=args.dtype,
                offline=args.offline,
                temperature=0.0,
            )
            eos_ids = _resolve_eos_ids(engine.model, engine.tok)
    elif control == "official_sampling":
        params, _ = resolve_calibration_params(
            args.model, pathlib.Path(args.out_dir), None, mock=bool(args.mock)
        )

    t0 = time.perf_counter()
    batch_size = _resolve_batch_size(str(getattr(args, "batch_size", "auto")), args.model)
    alpha_batch_size = _resolve_alpha_batch_size(
        str(getattr(args, "alpha_batch_size", "auto")), args.model
    )
    if not args.mock and my_tasks:
        print(
            f"[review_controls:{control}] Fast execution config: batch_size={batch_size} "
            f"alpha_batch_size={alpha_batch_size} tasks={len(my_tasks)}",
            flush=True,
        )

    if args.mock:
        for idx, task in enumerate(my_tasks, 1):
            if control == "forced_close_b1b":
                row = _run_forced_close_item(task, engine, mock=True)
            elif control == "counterfactual_controls":
                row = _run_counterfactual_item(task, engine, eos_ids, model_id=args.model, mock=True)
            elif control == "surgery_retention":
                row = _run_surgery_retention_item(
                    task, engine, eos_ids, model_id=args.model, mock=True
                )
            elif control == "strict341_alpha":
                row = _run_strict341_alpha_item(
                    task, engine, eos_ids, model_id=args.model, mock=True
                )
            elif control == "official_sampling":
                row = _run_official_sampling_item(task, engine, params, mock=True)
            else:
                raise ValueError(f"Unknown control: {control}")
            _append_jsonl_atomic(out_jsonl, row)
            if idx % 20 == 0 or idx == len(my_tasks):
                dt_s = time.perf_counter() - t0
                print(
                    f"  [{control}] {idx}/{len(my_tasks)} done ({dt_s:.1f}s, {dt_s / idx:.2f}s/it)",
                    flush=True,
                )
    elif my_tasks:
        assert engine is not None
        if control == "forced_close_b1b":
            _run_forced_close_batch(
                my_tasks, engine, batch_size=batch_size, out_jsonl=out_jsonl, t0=t0
            )
        elif control == "counterfactual_controls":
            _run_counterfactual_batch(
                my_tasks,
                engine,
                eos_ids,
                model_id=args.model,
                batch_size=batch_size,
                out_jsonl=out_jsonl,
                t0=t0,
            )
        elif control == "surgery_retention":
            _run_surgery_retention_grouped(
                my_tasks,
                engine,
                eos_ids,
                model_id=args.model,
                alpha_batch_size=alpha_batch_size,
                out_jsonl=out_jsonl,
                t0=t0,
            )
        elif control == "strict341_alpha":
            _run_strict341_alpha_grouped(
                my_tasks,
                engine,
                eos_ids,
                model_id=args.model,
                alpha_batch_size=alpha_batch_size,
                out_jsonl=out_jsonl,
                t0=t0,
            )
        elif control == "official_sampling":
            _run_official_sampling_batched(
                my_tasks,
                engine,
                params,
                batch_size=batch_size,
                out_jsonl=out_jsonl,
                t0=t0,
            )
        else:
            raise ValueError(f"Unknown control: {control}")

    if args.shard_id >= 0:
        return {"shard_id": args.shard_id, "written": len(my_tasks)}
    return _dispatch_summarize(control, args.model, model_dir, profile, cache_path, summary_path)


def _resolve_batch_size(batch_arg: str, model_id: str) -> int:
    raw = str(batch_arg or "auto").strip().lower()
    if raw.isdigit():
        return max(1, int(raw))
    try:
        import torch

        if not torch.cuda.is_available():
            return 1
        vram_gib = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    except Exception:
        return 1
    low = model_id.lower()
    if "qwen4" in low or "35b" in low or "32b" in low:
        return 8 if vram_gib >= 70.0 else (4 if vram_gib >= 36.0 else 1)
    if "9b" in low or "nemotron" in low or "8b" in low:
        return 16 if vram_gib >= 36.0 else (8 if vram_gib >= 20.0 else 2)
    return 32 if vram_gib >= 36.0 else (16 if vram_gib >= 20.0 else 8)


def _resolve_alpha_batch_size(alpha_arg: str, model_id: str) -> int:
    raw = str(alpha_arg or "auto").strip().lower()
    if raw.isdigit():
        return max(1, int(raw))
    try:
        import torch

        if not torch.cuda.is_available():
            return 5
        vram_gib = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    except Exception:
        return 5
    low = model_id.lower()
    if "qwen4" in low or "35b" in low:
        return 5 if vram_gib >= 70.0 else 3
    return 5


def _run_forced_close_batch(
    tasks: list[dict[str, Any]],
    engine: Any,
    *,
    batch_size: int,
    out_jsonl: pathlib.Path,
    t0: float,
) -> None:
    close_block = f"{P_TERM}\n</think>\n"
    t_inj = len(engine.tok.encode(close_block, add_special_tokens=False))
    chunk_n = max(batch_size, 32)
    done = 0
    for start in range(0, len(tasks), chunk_n):
        chunk = tasks[start : start + chunk_n]
        prompts = [
            f"{engine.build_prompt_prefix(str(t['item']['prompt']), enable_thinking=True)}{t['t_think']}{close_block}"
            for t in chunk
        ]
        outs = engine.batch_decode_raw(
            prompts, max_new_tokens=1024, batch_size=batch_size, log_entropies=False
        )
        for task, out in zip(chunk, outs):
            item = task["item"]
            split = task["split"]
            uid = str(item["uid"])
            a_final = strip_special_end_tokens(out["raw_text"]).lstrip("\n").strip()
            t_final = int(out["total_gen_tokens"])
            t_think = int(task["b1b_T_think"])
            if split == "math500":
                gold = str(item.get("gold", item.get("answer", "")))
                z = 1 if grade_math500_answer(a_final, gold) else 0
            else:
                g = grade_item(item, a_final)
                z = int(g["z"])
            row = {
                "key": task["key"],
                "split": split,
                "uid": uid,
                "slice": item.get("slice", f"L{item.get('level', 0)}"),
                "a_final": a_final,
                "z": z,
                "T_think": t_think,
                "T_inj": t_inj,
                "T_final": t_final,
                "T_total": t_think + t_inj + t_final,
                "has_4gram_loop": bool(has_4gram_repetition_loop(a_final)),
                "has_cot_spillover": bool(has_cot_spillover(a_final)),
                "latency_ms": float(task["b1b_latency_ms"]) + float(out["latency_ms"]),
            }
            _append_jsonl_atomic(out_jsonl, row)
            done += 1
        dt_s = time.perf_counter() - t0
        print(
            f"  [forced_close_b1b] {done}/{len(tasks)} done ({dt_s:.1f}s, {dt_s / max(1, done):.2f}s/it)",
            flush=True,
        )


def _run_counterfactual_batch(
    tasks: list[dict[str, Any]],
    engine: Any,
    eos_ids: set[int],
    *,
    model_id: str,
    batch_size: int,
    out_jsonl: pathlib.Path,
    t0: float,
) -> None:
    text_subs = {
        "dense_c_close",
        "collateral_c_close",
        "placebo_bridge",
        "collateral_placebo",
        "collateral_c_post",
    }
    text_tasks = [t for t in tasks if str(t["sub_exp"]) in text_subs]
    state_tasks = [t for t in tasks if str(t["sub_exp"]) not in text_subs]
    done = 0
    total = len(tasks)

    # 1. Batched text-only counterfactual controls (10-20x faster than B=1)
    chunk_n = max(batch_size, 32)
    for start in range(0, len(text_tasks), chunk_n):
        chunk = text_tasks[start : start + chunk_n]
        clamped_list: list[str] = []
        for task in chunk:
            prompt = str(task["item"]["prompt"])
            t_think = str(task["t_think"])
            sub = str(task["sub_exp"])
            pref = engine.build_prompt_prefix(prompt, enable_thinking=True)
            if sub in ("dense_c_close", "collateral_c_close"):
                clamped_list.append(f"{pref}{t_think}\n</think>\n")
            elif sub in ("placebo_bridge", "collateral_placebo"):
                bridge = engine._render_turn2_user_bridge(PLACEBO_BRIDGE_INSTRUCTION)
                if bridge:
                    clamped_list.append(f"{pref}{t_think}\n</think>{bridge}")
                else:
                    clamped_list.append(f"{pref}{t_think}\n</think>\n[{PLACEBO_BRIDGE_INSTRUCTION}]\n")
            elif sub == "collateral_c_post":
                g1 = run_gate1_lexical(prompt)
                close_block, _ = engine._build_reanchor_for_engine(
                    False, g1.anchor_clause, "post_stripped"
                )
                clamped_list.append(f"{pref}{t_think}{close_block}")
            else:
                raise ValueError(f"Unexpected text counterfactual sub_exp: {sub}")

        outs = engine.batch_decode_raw(
            clamped_list, max_new_tokens=1024, batch_size=batch_size, log_entropies=False
        )
        for task, out in zip(chunk, outs):
            item = task["item"]
            a_final = strip_special_end_tokens(out["raw_text"]).lstrip("\n").strip()
            g = grade_ifeval_item(item, a_final)
            z_val = int(g["prompt_strict"])
            row = {
                "key": task["key"],
                "sub_exp": str(task["sub_exp"]),
                "uid": str(item["uid"]),
                "think_exhausted": bool(task["think_exhausted"]),
                "a_final": a_final,
                "z": z_val,
                "prompt_strict": bool(z_val),
                "gen_tokens": int(out["total_gen_tokens"]),
                "latency_ms": float(out["latency_ms"]),
            }
            _append_jsonl_atomic(out_jsonl, row)
            done += 1
        dt_s = time.perf_counter() - t0
        print(
            f"  [counterfactual_controls] {done}/{total} done ({dt_s:.1f}s, {dt_s / max(1, done):.2f}s/it)",
            flush=True,
        )

    # 2. Hybrid state-surgery controls (grouped by uid so shared prefill applies when multiple exist)
    if state_tasks:
        from scripts.ext_deltanet_blend import generate_with_blended_deltanet_multi_alpha

        by_uid: dict[str, list[dict[str, Any]]] = {}
        for t in state_tasks:
            by_uid.setdefault(str(t["item"]["uid"]), []).append(t)
        for uid, grp in by_uid.items():
            item = grp[0]["item"]
            cfgs = [
                {
                    "alpha": 0.75,
                    "blend_conv": str(t["sub_exp"]) == "collateral_conv_kv_075",
                    "evict_think_kv": True,
                }
                for t in grp
            ]
            res_list = generate_with_blended_deltanet_multi_alpha(
                engine.model,
                engine.tok,
                eos_ids,
                str(item["prompt"]),
                str(grp[0]["t_think"]),
                cfgs,
                max_ans_tokens=1024,
                model_id=model_id,
                max_alpha_batch=len(cfgs),
            )
            for task, res in zip(grp, res_list):
                a_final = strip_special_end_tokens(str(res["a_final"])).lstrip("\n").strip()
                g = grade_ifeval_item(item, a_final)
                z_val = int(g["prompt_strict"])
                row = {
                    "key": task["key"],
                    "sub_exp": str(task["sub_exp"]),
                    "uid": uid,
                    "think_exhausted": bool(task["think_exhausted"]),
                    "a_final": a_final,
                    "z": z_val,
                    "prompt_strict": bool(z_val),
                    "gen_tokens": int(res["gen_tokens"]),
                    "latency_ms": float(res["total_latency_ms"]),
                }
                _append_jsonl_atomic(out_jsonl, row)
                done += 1
            if done % 20 == 0 or done == total:
                dt_s = time.perf_counter() - t0
                print(
                    f"  [counterfactual_controls] {done}/{total} done ({dt_s:.1f}s, {dt_s / max(1, done):.2f}s/it)",
                    flush=True,
                )


def _run_surgery_retention_grouped(
    tasks: list[dict[str, Any]],
    engine: Any,
    eos_ids: set[int],
    *,
    model_id: str,
    alpha_batch_size: int,
    out_jsonl: pathlib.Path,
    t0: float,
) -> None:
    """Groups Stage 3 hard-math tasks by uid so each item prefills ONCE and decodes 5 alphas in lockstep."""
    from scripts.ext_deltanet_blend import generate_with_blended_deltanet_multi_alpha

    by_uid: dict[str, list[dict[str, Any]]] = {}
    for t in tasks:
        by_uid.setdefault(str(t["uid"]), []).append(t)

    done = 0
    total = len(tasks)
    for uid, grp in by_uid.items():
        item = grp[0]["item"]
        source = str(grp[0]["source"])
        cfgs = [
            {
                "alpha": float(t["alpha"]),
                "blend_conv": str(t["mode"]) == "conv_kv",
                "evict_think_kv": str(t["mode"]) == "conv_kv",
            }
            for t in grp
        ]
        res_list = generate_with_blended_deltanet_multi_alpha(
            engine.model,
            engine.tok,
            eos_ids,
            str(item["prompt"]),
            str(grp[0]["t_think"]),
            cfgs,
            max_ans_tokens=1024,
            model_id=model_id,
            max_alpha_batch=alpha_batch_size,
        )
        for task, res in zip(grp, res_list):
            a_final = strip_special_end_tokens(str(res["a_final"])).lstrip("\n").strip()
            if source == "math500_l45":
                gold = str(item.get("gold", item.get("answer", "")))
                z = 1 if grade_math500_answer(a_final, gold) else 0
            else:
                z = int(grade_gsm8k(a_final, float(item["gold"])))
            row = {
                "key": task["key"],
                "mode": str(task["mode"]),
                "alpha": float(task["alpha"]),
                "uid": uid,
                "source": source,
                "thinking_helped": bool(task["thinking_helped"]),
                "a_final": a_final,
                "z": z,
                "gen_tokens": int(res["gen_tokens"]),
                "latency_ms": float(res["total_latency_ms"]),
            }
            _append_jsonl_atomic(out_jsonl, row)
            done += 1
        dt_s = time.perf_counter() - t0
        print(
            f"  [surgery_retention] {done}/{total} done ({dt_s:.1f}s, {dt_s / max(1, done):.2f}s/it)",
            flush=True,
        )


def _run_strict341_alpha_grouped(
    tasks: list[dict[str, Any]],
    engine: Any,
    eos_ids: set[int],
    *,
    model_id: str,
    alpha_batch_size: int,
    out_jsonl: pathlib.Path,
    t0: float,
) -> None:
    """Runs strict341_ehurt via shared-prefill B=5 alpha batching and dev60_ifeval online zero-tok."""
    from scripts.ext_deltanet_blend import generate_with_blended_deltanet_multi_alpha

    ehurt_tasks = [t for t in tasks if str(t["split"]) == "strict341_ehurt"]
    dev_tasks = [t for t in tasks if str(t["split"]) != "strict341_ehurt"]
    done = 0
    total = len(tasks)

    by_uid: dict[str, list[dict[str, Any]]] = {}
    for t in ehurt_tasks:
        by_uid.setdefault(str(t["item"]["uid"]), []).append(t)

    for uid, grp in by_uid.items():
        item = grp[0]["item"]
        cfgs = [
            {"alpha": float(t["alpha"]), "blend_conv": True, "evict_think_kv": True}
            for t in grp
        ]
        res_list = generate_with_blended_deltanet_multi_alpha(
            engine.model,
            engine.tok,
            eos_ids,
            str(item["prompt"]),
            str(grp[0]["t_think"]),
            cfgs,
            max_ans_tokens=1024,
            model_id=model_id,
            max_alpha_batch=alpha_batch_size,
        )
        for task, res in zip(grp, res_list):
            a_final = strip_special_end_tokens(str(res["a_final"])).lstrip("\n").strip()
            g = grade_ifeval_item(item, a_final)
            row = {
                "key": task["key"],
                "split": "strict341_ehurt",
                "alpha": float(task["alpha"]),
                "uid": uid,
                "a_final": a_final,
                "z": int(g["prompt_strict"]),
                "latency_ms": float(res["total_latency_ms"]),
            }
            _append_jsonl_atomic(out_jsonl, row)
            done += 1
        if done % 20 == 0 or done == len(ehurt_tasks):
            dt_s = time.perf_counter() - t0
            print(
                f"  [strict341_alpha] {done}/{total} done ({dt_s:.1f}s, {dt_s / max(1, done):.2f}s/it)",
                flush=True,
            )

    for task in dev_tasks:
        row = _run_strict341_alpha_item(
            task, engine, eos_ids, model_id=model_id, mock=False
        )
        _append_jsonl_atomic(out_jsonl, row)
        done += 1
        if done % 20 == 0 or done == total:
            dt_s = time.perf_counter() - t0
            print(
                f"  [strict341_alpha] {done}/{total} done ({dt_s:.1f}s, {dt_s / max(1, done):.2f}s/it)",
                flush=True,
            )


def _plan_capped_think_from_s1(
    engine: Any,
    pref: str,
    s1: dict[str, Any],
    *,
    anchor_clause: str,
    max_ans_tokens: int,
    allow_budget_force: bool,
    anchor_locus: str = "post_stripped",
) -> tuple[dict[str, Any] | None, tuple[str, int] | None, Any]:
    """Mirrors CBARRDualModeEngine.run_capped_think_and_anchor without issuing a decode call.

    Returns ``(done_result, cont_request, finalize_fn)`` where either ``done_result`` is already
    complete or ``cont_request = (cont_prefix, max_new_tokens)`` should be batch-decoded and passed
    to ``finalize_fn(s2_out)``.
    """
    raw1 = s1["raw_text"]
    clean_raw1 = re.sub(r"^\s*<think>\s*", "", raw1)

    if "</think>" in clean_raw1:
        t_think, t_after = clean_raw1.split("</think>", 1)
        t_think_toks = len(engine.tok.encode(t_think, add_special_tokens=False))
        if not anchor_clause and s1["hit_eos"]:
            t_final_clean = strip_special_end_tokens(t_after).lstrip("\n").strip()
            t_final_toks = max(0, s1["total_gen_tokens"] - t_think_toks)
            return (
                {
                    "t_think": t_think,
                    "a_final": t_final_clean,
                    "T_probe": 0,
                    "T_think": t_think_toks,
                    "T_wasted": 0,
                    "T_inj": 0,
                    "T_final": t_final_toks,
                    "T_total": s1["total_gen_tokens"],
                    "calls": 1,
                    "truncated": False,
                    "think_exhausted": False,
                    "latency_ms": s1["latency_ms"],
                },
                None,
                None,
            )
        if not anchor_clause and not s1["hit_eos"]:
            after_clean_toks = max(0, s1["total_gen_tokens"] - t_think_toks)
            rem_ans = max(1, max_ans_tokens - after_clean_toks)
            cont2_pref = pref + clean_raw1

            def _fin_b2(s2: dict[str, Any]) -> dict[str, Any]:
                a_final = strip_special_end_tokens(t_after + s2["raw_text"]).lstrip("\n").strip()
                return {
                    "t_think": t_think,
                    "a_final": a_final,
                    "T_probe": 0,
                    "T_think": t_think_toks,
                    "T_wasted": 0,
                    "T_inj": 0,
                    "T_final": after_clean_toks + s2["total_gen_tokens"],
                    "T_total": s1["total_gen_tokens"] + s2["total_gen_tokens"],
                    "calls": 1,
                    "truncated": False,
                    "think_exhausted": False,
                    "latency_ms": s1["latency_ms"] + s2["latency_ms"],
                }

            return None, (cont2_pref, int(rem_ans)), _fin_b2

        t_wasted = max(0, s1["total_gen_tokens"] - t_think_toks)
        close_block, vis_prefix = engine._build_reanchor_for_engine(
            False, anchor_clause, anchor_locus
        )
        cont_prefix = pref + t_think + close_block
        t_inj_toks = len(engine.tok.encode(close_block, add_special_tokens=False))
        truncated = False
    else:
        if not allow_budget_force:
            return (
                {
                    "t_think": strip_special_end_tokens(clean_raw1),
                    "a_final": "",
                    "T_probe": 0,
                    "T_think": s1["total_gen_tokens"],
                    "T_wasted": 0,
                    "T_inj": 0,
                    "T_final": 0,
                    "T_total": s1["total_gen_tokens"],
                    "calls": 1,
                    "truncated": True,
                    "think_exhausted": True,
                    "latency_ms": s1["latency_ms"],
                },
                None,
                None,
            )
        t_think = strip_special_end_tokens(clean_raw1)
        t_think_toks = s1["total_gen_tokens"]
        t_wasted = 0
        close_block, vis_prefix = engine._build_reanchor_for_engine(
            True, anchor_clause, anchor_locus
        )
        cont_prefix = pref + t_think + close_block
        t_inj_toks = len(engine.tok.encode(close_block, add_special_tokens=False))
        truncated = True

    def _fin_reanchor(s2: dict[str, Any]) -> dict[str, Any]:
        s2_clean = strip_special_end_tokens(s2["raw_text"]).lstrip("\n").strip()
        a_final = f"{vis_prefix}{s2_clean}".strip() if vis_prefix else s2_clean
        return {
            "t_think": t_think,
            "a_final": a_final,
            "T_probe": 0,
            "T_think": t_think_toks,
            "T_wasted": t_wasted,
            "T_inj": t_inj_toks,
            "T_final": s2["total_gen_tokens"],
            "T_total": t_think_toks + t_wasted + t_inj_toks + s2["total_gen_tokens"],
            "calls": 1,
            "truncated": truncated,
            "think_exhausted": False,
            "latency_ms": s1["latency_ms"] + s2["latency_ms"],
        }

    return None, (cont_prefix, int(max_ans_tokens)), _fin_reanchor


def _build_probe_dict_from_raw(
    engine: Any, prompt: str, g1: Any, base_pref: str, res: dict[str, Any]
) -> dict[str, Any]:
    """Converts a raw 32-token batched decode dict into the exact Gate-2 probe schema."""
    is_mc = "(A)" in prompt and "(B)" in prompt
    is_pure_math = bool(g1.phi_sym and not g1.phi_prec and not g1.phi_plan)
    ents = list(res.get("step_entropies") or [])
    clean_fast = strip_special_end_tokens(res["raw_text"]).strip()
    low = clean_fast.lower()
    concise_probe = is_mc or is_pure_math
    inertia = int(
        (concise_probe and res["content_tokens"] > 16)
        or any(w in low for w in INERTIA_MARKERS)
    )

    def _h_stats(k: int) -> tuple[float, float]:
        sub = ents[:k]
        if not sub:
            return 0.0, 0.0
        return float(np.mean(sub)), float(np.max(sub))

    h4_mean, h4_max = _h_stats(4)
    h8_mean, h8_max = _h_stats(8)
    h16_mean, h16_max = _h_stats(16)
    h_first = float(ents[0]) if ents else 0.0
    return {
        "base_pref": base_pref,
        "ans_prefix": "",
        "probe_raw_text": res["raw_text"],
        "fast_answer": clean_fast,
        "hit_eos": bool(res["hit_eos"]),
        "T_probe": int(res["total_gen_tokens"]),
        "m_content": int(res["content_tokens"]),
        "H_first": h_first,
        "H_1": h_first,
        "H_4_mean": h4_mean,
        "H_4_max": h4_max,
        "H_8_mean": h8_mean,
        "H_8_max": h8_max,
        "H_16_mean": h16_mean,
        "H_16_max": h16_max,
        "H_mean": float(np.mean(ents)) if ents else 0.0,
        "H_max": float(np.max(ents)) if ents else 0.0,
        "step_entropies": ents,
        "I_inertia": inertia,
        "I_inertia_4": engine._prefix_inertia_flag(res, clean_fast, concise_probe, 4),
        "I_inertia_8": engine._prefix_inertia_flag(res, clean_fast, concise_probe, 8),
        "I_inertia_16": engine._prefix_inertia_flag(res, clean_fast, concise_probe, 16),
        "latency_ms": float(res["latency_ms"]),
    }


def _execute_dedup_cont_requests(
    engine: Any,
    reqs: list[tuple[str, int]],
    *,
    batch_size: int,
    seed_offset: int,
) -> dict[tuple[str, int], dict[str, Any]]:
    """Deduplicates (cont_prefix, max_new_tokens) requests and runs them in batched passes."""
    unique_by_len: dict[int, list[str]] = {}
    seen: set[tuple[str, int]] = set()
    for pref, m_toks in reqs:
        key = (pref, int(m_toks))
        if key not in seen:
            seen.add(key)
            unique_by_len.setdefault(int(m_toks), []).append(pref)
    resolved: dict[tuple[str, int], dict[str, Any]] = {}
    for off_i, (m_toks, prefs) in enumerate(sorted(unique_by_len.items())):
        outs = engine.batch_decode_raw(
            prefs,
            max_new_tokens=m_toks,
            batch_size=batch_size,
            log_entropies=False,
            seed_offset=seed_offset + off_i * 17,
        )
        for p, o in zip(prefs, outs):
            resolved[(p, m_toks)] = o
    return resolved


def _run_official_sampling_batched(
    tasks: list[dict[str, Any]],
    engine: Any,
    params: Any,
    *,
    batch_size: int,
    out_jsonl: pathlib.Path,
    t0: float,
) -> None:
    """Runs Stage 5 official_sampling in chunked bulk-batched passes (~15-20x faster than B=1)."""
    if batch_size <= 1:
        for idx, task in enumerate(tasks, 1):
            row = _run_official_sampling_item(task, engine, params, mock=False)
            _append_jsonl_atomic(out_jsonl, row)
            if idx % 20 == 0 or idx == len(tasks):
                dt_s = time.perf_counter() - t0
                print(
                    f"  [official_sampling] {idx}/{len(tasks)} done ({dt_s:.1f}s, {dt_s / idx:.2f}s/it)",
                    flush=True,
                )
        return

    by_seed: dict[int, list[dict[str, Any]]] = {}
    for t in tasks:
        by_seed.setdefault(int(t["seed"]), []).append(t)

    def _grade_pack(item: dict[str, Any], res: dict[str, Any]) -> dict[str, Any]:
        g = grade_item(item, str(res.get("a_final", "")))
        return {
            "z": int(g["z"]),
            "T_probe": int(res.get("T_probe", 0)),
            "T_think": int(res.get("T_think", 0)),
            "T_inj": int(res.get("T_inj", 0)),
            "T_final": int(res.get("T_final", 0)),
            "T_total": int(res.get("T_total", 0)),
            "calls": int(res.get("calls", 1)),
            "truncated": bool(res.get("truncated", False)),
            "think_exhausted": bool(res.get("think_exhausted", False)),
            "has_4gram_loop": bool(
                has_4gram_repetition_loop(
                    str(res.get("t_think", "")) + " " + str(res.get("a_final", ""))
                )
            ),
            "latency_ms": float(res.get("latency_ms", 0.0)),
            "a_final": str(res.get("a_final", "")),
        }

    done = 0
    total = len(tasks)
    chunk_n = max(batch_size * 2, 32)

    for seed, s_tasks in sorted(by_seed.items()):
        engine.sampling_seed = seed
        for c_idx, start in enumerate(range(0, len(s_tasks), chunk_n)):
            chunk = s_tasks[start : start + chunk_n]
            m_n = len(chunk)
            prompts = [str(t["item"]["prompt"]) for t in chunk]
            g1s = [run_gate1_lexical(p) for p in prompts]
            b0_prefs = [engine.build_prompt_prefix(p, enable_thinking=False) for p in prompts]
            think_prefs = [engine.build_prompt_prefix(p, enable_thinking=True) for p in prompts]

            # Pass 1: B0 (direct non-thinking)
            b0_outs = engine.batch_decode_raw(
                b0_prefs,
                max_new_tokens=1024,
                batch_size=batch_size,
                log_entropies=False,
                seed_offset=100 + c_idx,
            )
            b0_dicts: list[dict[str, Any]] = []
            for item, out in zip([t["item"] for t in chunk], b0_outs):
                raw_d = {
                    "t_think": "",
                    "a_final": strip_special_end_tokens(out["raw_text"]).strip(),
                    "T_probe": 0,
                    "T_think": 0,
                    "T_wasted": 0,
                    "T_inj": 0,
                    "T_final": int(out["total_gen_tokens"]),
                    "T_total": int(out["total_gen_tokens"]),
                    "calls": 1,
                    "truncated": False,
                    "think_exhausted": False,
                    "latency_ms": float(out["latency_ms"]),
                }
                b0_dicts.append(_grade_pack(item, raw_d))

            # Pass 2: B1b Stage-1 (B=2048)
            b1b_s1_list = engine.batch_decode_raw(
                think_prefs,
                max_new_tokens=2048,
                batch_size=batch_size,
                log_entropies=False,
                seed_offset=200 + c_idx,
            )

            # Pass 3: Gate-2 fast probe (32 tok, exact Shannon entropies)
            probe_raws = engine.batch_decode_raw(
                b0_prefs,
                max_new_tokens=32,
                batch_size=batch_size,
                log_entropies=True,
                seed_offset=300 + c_idx,
            )
            probes = [
                _build_probe_dict_from_raw(engine, prompts[i], g1s[i], b0_prefs[i], probe_raws[i])
                for i in range(m_n)
            ]

            # Plan B1b, B1b_FC, s1(250), M2, and M2-Adapt Stage-2 continuations in one unified pass
            b1b_plans: list[tuple[Any, Any, Any]] = []
            fc_plans: list[tuple[Any, Any, Any]] = []
            s1_250_plans: list[tuple[Any, Any, Any]] = []
            m2_plans: list[tuple[str, Any, Any, Any]] = []
            m2a_plans: list[tuple[str, Any, Any, Any]] = []
            cont_reqs: list[tuple[str, int]] = []

            for i in range(m_n):
                pref = think_prefs[i]
                s1_full = b1b_s1_list[i]
                g1 = g1s[i]
                probe = probes[i]

                # B1b (unclosed 2048)
                d_b1b, r_b1b, f_b1b = _plan_capped_think_from_s1(
                    engine, pref, s1_full, anchor_clause="", max_ans_tokens=1024, allow_budget_force=False
                )
                b1b_plans.append((d_b1b, r_b1b, f_b1b))
                if r_b1b is not None:
                    cont_reqs.append(r_b1b)

                # B1b_FC (only differs if B1b exhausted)
                if d_b1b is not None and d_b1b.get("think_exhausted"):
                    d_fc, r_fc, f_fc = _plan_capped_think_from_s1(
                        engine, pref, s1_full, anchor_clause="", max_ans_tokens=1024, allow_budget_force=True
                    )
                    fc_plans.append((d_fc, r_fc, f_fc))
                    if r_fc is not None:
                        cont_reqs.append(r_fc)
                else:
                    fc_plans.append((None, None, None))

                # s1(250)
                s1_250_slice = engine._slice_precomputed_s1(s1_full, 250) or s1_full
                d_250, r_250, f_250 = _plan_capped_think_from_s1(
                    engine, pref, s1_250_slice, anchor_clause="", max_ans_tokens=1024, allow_budget_force=True
                )
                s1_250_plans.append((d_250, r_250, f_250))
                if r_250 is not None:
                    cont_reqs.append(r_250)

                # M2 & M2-Adapt routing decisions
                p_slow = float(score_gate2_probability(g1, probe, params))
                b_m2 = int(select_tiered_budget(prompts[i], g1, probe, float(params.tau_h_high)))
                anchor_str = g1.anchor_clause if (g1.phi_plan or g1.phi_prec) else ""

                if g1.phi_plan:
                    sl_m2 = engine._slice_precomputed_s1(s1_full, b_m2) or s1_full
                    dm, rm, fm = _plan_capped_think_from_s1(
                        engine, pref, sl_m2, anchor_clause=anchor_str, max_ans_tokens=1024, allow_budget_force=True
                    )
                    m2_plans.append(("plan", dm, rm, fm))
                    if rm is not None:
                        cont_reqs.append(rm)
                elif g1.phi_prec:
                    m2_plans.append(("b0", None, None, None))
                elif p_slow >= float(params.tau_prob):
                    sl_m2 = engine._slice_precomputed_s1(s1_full, b_m2) or s1_full
                    dm, rm, fm = _plan_capped_think_from_s1(
                        engine, pref, sl_m2, anchor_clause="", max_ans_tokens=1024, allow_budget_force=True
                    )
                    m2_plans.append(("slow", dm, rm, fm))
                    if rm is not None:
                        cont_reqs.append(rm)
                else:
                    if probe["hit_eos"] or 1024 <= probe["T_probe"]:
                        m2_plans.append(("fast_done", None, None, None))
                    else:
                        rem = 1024 - int(probe["T_probe"])
                        c_pref = probe["base_pref"] + probe["probe_raw_text"]
                        req_f = (c_pref, int(rem))
                        m2_plans.append(("fast_cont", None, req_f, None))
                        cont_reqs.append(req_f)

                if g1.phi_prec and not g1.phi_plan:
                    m2a_plans.append(("b0", None, None, None))
                elif g1.phi_plan or (p_slow >= float(params.tau_prob)):
                    b_adapt = (
                        512
                        if (not g1.phi_plan and float(probe.get("H_max", 0.0)) >= float(params.tau_h_high))
                        else (256 if not g1.phi_plan else b_m2)
                    )
                    sl_ad = engine._slice_precomputed_s1(s1_full, b_adapt) or s1_full
                    da, ra, fa = _plan_capped_think_from_s1(
                        engine, pref, sl_ad, anchor_clause=anchor_str, max_ans_tokens=1024, allow_budget_force=True
                    )
                    m2a_plans.append(("plan" if g1.phi_plan else "slow", da, ra, fa))
                    if ra is not None:
                        cont_reqs.append(ra)
                else:
                    m2a_plans.append(("same_m2", None, None, None))

            # Pass 4: Single deduplicated batched Stage-2 decode across all 5 systems!
            resolved = _execute_dedup_cont_requests(
                engine, cont_reqs, batch_size=batch_size, seed_offset=400 + c_idx
            )

            # Materialize, grade, and write chunk atomically
            for i in range(m_n):
                task = chunk[i]
                item = task["item"]
                probe = probes[i]
                b0_p = b0_dicts[i]

                d_b1b, r_b1b, f_b1b = b1b_plans[i]
                b1b_raw = d_b1b if d_b1b is not None else f_b1b(resolved[r_b1b])
                b1b_p = _grade_pack(item, b1b_raw)

                if b1b_p["think_exhausted"]:
                    d_fc, r_fc, f_fc = fc_plans[i]
                    fc_raw = d_fc if d_fc is not None else f_fc(resolved[r_fc])
                    fc_p = _grade_pack(item, fc_raw)
                else:
                    fc_p = dict(b1b_p)

                d_250, r_250, f_250 = s1_250_plans[i]
                s250_raw = d_250 if d_250 is not None else f_250(resolved[r_250])
                s250_p = _grade_pack(item, s250_raw)

                kind_m2, dm, rm, fm = m2_plans[i]
                if kind_m2 == "b0":
                    m2_p = dict(b0_p)
                elif kind_m2 == "fast_done":
                    fast_raw = {
                        "t_think": "",
                        "a_final": probe["fast_answer"],
                        "T_probe": 0,
                        "T_think": 0,
                        "T_inj": 0,
                        "T_final": int(probe["T_probe"]),
                        "T_total": int(probe["T_probe"]),
                        "calls": 1,
                        "truncated": not probe["hit_eos"],
                        "think_exhausted": False,
                        "latency_ms": float(probe["latency_ms"]),
                    }
                    m2_p = _grade_pack(item, fast_raw)
                elif kind_m2 == "fast_cont":
                    s_rem = resolved[rm]
                    combined = strip_special_end_tokens(probe["probe_raw_text"] + s_rem["raw_text"]).strip()
                    tot_toks = int(probe["T_probe"]) + int(s_rem["total_gen_tokens"])
                    fast_raw = {
                        "t_think": "",
                        "a_final": combined,
                        "T_probe": 0,
                        "T_think": 0,
                        "T_inj": 0,
                        "T_final": tot_toks,
                        "T_total": tot_toks,
                        "calls": 1,
                        "truncated": not s_rem["hit_eos"],
                        "think_exhausted": False,
                        "latency_ms": float(probe["latency_ms"]) + float(s_rem["latency_ms"]),
                    }
                    m2_p = _grade_pack(item, fast_raw)
                else:
                    m2_raw = dm if dm is not None else fm(resolved[rm])
                    if kind_m2 == "slow":
                        m2_raw = dict(m2_raw)
                        m2_raw["T_probe"] = int(probe["T_probe"])
                        m2_raw["T_total"] = int(m2_raw["T_total"]) + int(probe["T_probe"])
                        m2_raw["calls"] = 2
                    m2_p = _grade_pack(item, m2_raw)

                kind_a, da, ra, fa = m2a_plans[i]
                if kind_a == "b0":
                    m2a_p = dict(b0_p)
                elif kind_a == "same_m2":
                    m2a_p = dict(m2_p)
                else:
                    ad_raw = da if da is not None else fa(resolved[ra])
                    if kind_a == "slow":
                        ad_raw = dict(ad_raw)
                        ad_raw["T_probe"] = int(probe["T_probe"])
                        ad_raw["T_total"] = int(ad_raw["T_total"]) + int(probe["T_probe"])
                        ad_raw["calls"] = 2
                    m2a_p = _grade_pack(item, ad_raw)

                row = {
                    "key": task["key"],
                    "seed": seed,
                    "uid": str(item["uid"]),
                    "item": item,
                    "b0": b0_p,
                    "b1b": b1b_p,
                    "b1b_fc": fc_p,
                    "s1_250": s250_p,
                    "m2": m2_p,
                    "m2_adapt": m2a_p,
                }
                _append_jsonl_atomic(out_jsonl, row)
                done += 1

            dt_s = time.perf_counter() - t0
            print(
                f"  [official_sampling] seed={seed} {done}/{total} done ({dt_s:.1f}s, {dt_s / max(1, done):.2f}s/it)",
                flush=True,
            )


def _dispatch_summarize(
    control: str,
    model_id: str,
    model_dir: pathlib.Path,
    profile: dict[str, Any],
    cache_path: pathlib.Path,
    summary_path: pathlib.Path,
) -> dict[str, Any]:
    if control == "forced_close_b1b":
        return _summarize_forced_close(model_id, model_dir, cache_path, summary_path)
    if control == "counterfactual_controls":
        return _summarize_counterfactual(model_id, model_dir, cache_path, summary_path)
    if control == "surgery_retention":
        return _summarize_surgery_retention(model_id, cache_path, summary_path)
    if control == "strict341_alpha":
        return _summarize_strict341_alpha(model_id, model_dir, cache_path, summary_path)
    if control == "official_sampling":
        return _summarize_official_sampling(model_id, profile, cache_path, summary_path)
    raise ValueError(f"Unknown control: {control}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run C-BARR external-review GPU controls with multi-GPU sharding & caching."
    )
    parser.add_argument(
        "--control",
        required=True,
        choices=[*ALL_CONTROLS, "all"],
        help="Control experiment to execute.",
    )
    parser.add_argument("--model", required=True, help="HuggingFace model ID.")
    parser.add_argument("--out-dir", default="outputs", help="Root outputs directory.")
    parser.add_argument("--dtype", default="auto", choices=["auto", "bf16", "fp16", "fp32"])
    parser.add_argument("--shards", default="auto", help="'auto' or integer shard count.")
    parser.add_argument("--gpu-ids", default="", help="Optional comma-separated physical GPU IDs.")
    parser.add_argument("--seeds", default="42,43,44", help="Comma-separated seeds for official_sampling.")
    parser.add_argument("--collateral-n", type=int, default=100, help="B1b-passing items for collateral-harm audit.")
    parser.add_argument("--max-gsm", type=int, default=50, help="GSM8K-Hard items for surgery_retention.")
    parser.add_argument("--max-math", type=int, default=50, help="MATH-500 L4-L5 items for surgery_retention.")
    parser.add_argument("--limit", type=int, default=0, help="Optional cap on tasks (0=all).")
    parser.add_argument(
        "--batch-size",
        default="auto",
        help="HF batched generation size ('auto' or integer; 1 disables batching).",
    )
    parser.add_argument(
        "--alpha-batch-size",
        default="auto",
        help="Lockstep alpha batch size for Stage 3/4 hybrid state surgery ('auto' or integer).",
    )
    parser.add_argument("--offline", action="store_true", help="Load HF checkpoints locally only.")
    parser.add_argument("--mock", action="store_true", help="Deterministic CPU mock execution.")
    parser.add_argument(
        "--resummarize-only",
        action="store_true",
        help="CPU-only re-aggregation from existing JSONL caches.",
    )
    # Internal worker arguments
    parser.add_argument("--shard-id", type=int, default=-1, help=argparse.SUPPRESS)
    parser.add_argument("--num-shards", type=int, default=1, help=argparse.SUPPRESS)
    parser.add_argument("--shard-out", default="", help=argparse.SUPPRESS)
    args = parser.parse_args()

    model_dir = pathlib.Path(args.out_dir) / model_slug(args.model)
    model_dir.mkdir(parents=True, exist_ok=True)
    controls = list(ALL_CONTROLS) if args.control == "all" else [args.control]

    for ctrl in controls:
        res = _execute_single_control(ctrl, args, model_dir)
        print(f"[review_controls:{ctrl}] DONE -> {args.model}")
        if args.shard_id < 0 and isinstance(res, dict):
            compact = {k: v for k, v in res.items() if k not in ("version", "per_seed")}
            print(json.dumps(compact, indent=2)[:800])


if __name__ == "__main__":
    main()
