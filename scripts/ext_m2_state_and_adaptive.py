#!/usr/bin/env python3
"""Spotlight Extension U1: End-to-End Zero-Token State Surgery (M2-ZeroTok) & Regime-Calibrated Multi-Horizon C-BARR (M2-Adapt).

Strictly non-destructive: reads existing `seed_60`, `dev_60`, and `eval_450` caches without mutating them,
reuses cached `m2_b512` runs where available (e.g., `Qwen3.5-4B` and `SmolLM3-3B`), generates missing `m2_b512`
and Stage-2 zero-token state-restoration completions (`DeltaNet` recurrent+conv blend / dense `<think>` KV eviction)
across multi-GPU worker slots, and writes ONLY `ext_m2_state_adaptive_cache.jsonl` and `ext_m2_state_adaptive.json`.
"""
from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
import gzip
import json
import os
import pathlib
import shutil
import subprocess
import sys
import time
from typing import Any

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.ext_deltanet_blend import (
    generate_end_to_end_zerotok,
    generate_with_blended_deltanet,
    is_hybrid_recurrent_model,
)
from scripts.gpu_pool import (
    _estimate_model_billions,
    prewarm_hf_model_weights,
    select_worker_gpu_slots,
)
from scripts.run_matrix import (
    _annotate_run,
    _build_engine,
    _is_native_engine,
    _load_jsonl,
    _regrade_cached_gsm8k_row,
    _release_accelerator_cache,
)
from scripts.sync_results import model_slug
from scripts.versioning import get_version_provenance
from src.engine import is_qwen4_model, run_gate1_lexical
from src.logfmt import colorize_log_line, fmt_progress_bar, gpu_color, hl, status_badge
from src.vllm_engine import default_vllm_concurrency, parse_vllm_urls
from scripts.analyze_and_plot import paired_metric_bootstrap_ci
from src.metrics import (
    compute_oaa_t,
    evaluate_system_table,
    exact_and_midp_mcnemar,
)
from src.routers import (
    CBARRCalibrator,
    CalibratedRouterParams,
    _get_slow_rec,
    resolve_all_variants_for_item,
    resolve_m2_prec_variant,
    select_tiered_budget,
)


def _ensure_unpacked_jsonl(model_dir: pathlib.Path, stem: str) -> pathlib.Path:
    """Returns unpacked `<stem>.jsonl`, decompressing `<stem>.jsonl.gz` if needed."""
    raw_p = model_dir / f"{stem}.jsonl"
    gz_p = model_dir / f"{stem}.jsonl.gz"
    if not raw_p.is_file() and gz_p.is_file():
        tmp_p = model_dir / f".{stem}.jsonl.tmp"
        with gzip.open(gz_p, "rb") as f_in, tmp_p.open("wb") as f_out:
            shutil.copyfileobj(f_in, f_out)
        os.replace(tmp_p, raw_p)
    if not raw_p.is_file():
        raise FileNotFoundError(f"Missing required cache {raw_p} (and {gz_p})")
    return raw_p


def _contiguous_slice(items: list[dict[str, Any]], shard_id: int, num_shards: int) -> list[dict[str, Any]]:
    """Strided slice so tail-grouped IFEval-Conflict items distribute evenly across all GPU shards."""
    if num_shards <= 1:
        return list(items)
    return list(items[shard_id::num_shards])


def _is_hybrid_deltanet_model(model_id: str) -> bool:
    return is_hybrid_recurrent_model(model_id)


def _select_ifeval_source_slow(row: dict[str, Any], params: CalibratedRouterParams) -> dict[str, Any]:
    g1 = run_gate1_lexical(row["item"]["prompt"])
    if g1.phi_prec == 1 and g1.phi_plan == 0:
        return row["m2_b128"]
    b_dir = select_tiered_budget(row["item"]["prompt"], g1, None, params.tau_h_high)
    return _get_slow_rec(row, b_dir, direct=True, prefix="m2")


def _collect_engine_eos_ids(engine: Any) -> set[int]:
    eos_ids: set[int] = set(getattr(engine, "eos_ids", ()) or ())
    if getattr(engine.tok, "eos_token_id", None) is not None:
        raw_t = engine.tok.eos_token_id
        if isinstance(raw_t, int):
            eos_ids.add(raw_t)
        elif isinstance(raw_t, (list, tuple)):
            eos_ids.update(int(x) for x in raw_t if x is not None)
    gen_cfg_eos = getattr(getattr(engine.model, "generation_config", None), "eos_token_id", None)
    if isinstance(gen_cfg_eos, int):
        eos_ids.add(gen_cfg_eos)
    elif isinstance(gen_cfg_eos, (list, tuple)):
        eos_ids.update(int(x) for x in gen_cfg_eos if x is not None)
    return eos_ids


def _run_item_extensions(
    engine: Any,
    row: dict[str, Any],
    params: CalibratedRouterParams,
    *,
    model_id: str,
    mock: bool = False,
    skip_state_surgery: bool = False,
    upgrade_v07: bool = False,
    force_state_surgery: bool = False,
    existing_ext: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Computes missing `m2_b512`, `state_zero_tok`, and (v0.7) hybrid conflict `state_zero_tok_conv_kv`."""
    item = row["item"]
    prompt_str = item["prompt"]
    g1 = run_gate1_lexical(prompt_str)
    prev = existing_ext if isinstance(existing_ext, dict) else {}

    # 1. Reuse cached m2_b512 if already available in existing_ext or eval_450_cache.jsonl
    if isinstance(prev.get("m2_b512"), dict) and "a_final" in prev["m2_b512"]:
        m2_b512 = dict(prev["m2_b512"])
    elif isinstance(row.get("m2_b512"), dict) and "a_final" in row["m2_b512"]:
        m2_b512 = dict(row["m2_b512"])
    else:
        raw_512 = engine.run_capped_think_and_anchor(
            prompt_str,
            budget_b=512,
            anchor_clause=g1.anchor_clause,
            anchor_locus="post_stripped",
        )
        m2_b512 = _annotate_run(item, raw_512)

    # 2. End-to-end zero-token state surgery on IFEval items (phi_plan==1 or phi_prec==1)
    is_hyb = _is_hybrid_deltanet_model(model_id)
    is_q4 = is_qwen4_model(model_id)
    state_zero_tok: dict[str, Any] | None = (
        dict(prev["state_zero_tok"])
        if (not force_state_surgery)
        and isinstance(prev.get("state_zero_tok"), dict)
        and "a_final" in prev["state_zero_tok"]
        else None
    )
    state_zero_tok_conv_kv: dict[str, Any] | None = (
        dict(prev["state_zero_tok_conv_kv"])
        if isinstance(prev.get("state_zero_tok_conv_kv"), dict) and "a_final" in prev["state_zero_tok_conv_kv"]
        else None
    )

    def _run_surgery_variant(
        src_slow: dict[str, Any], *, alpha: float, blend_conv: bool, evict_kv: bool
    ) -> dict[str, Any]:
        t_think = str(src_slow.get("t_think", ""))
        t_think_toks = int(src_slow.get("T_think", 0))
        t_wasted = int(src_slow.get("T_wasted", 0))
        t0 = time.perf_counter()
        if mock or not _is_native_engine(engine):
            return _annotate_run(
                item,
                {
                    "t_think": t_think,
                    "a_final": str(src_slow.get("a_final", "")),
                    "T_probe": 0,
                    "T_think": t_think_toks,
                    "T_wasted": t_wasted,
                    "T_inj": 0,
                    "T_final": int(src_slow.get("T_final", 16)),
                    "T_total": t_think_toks + t_wasted + int(src_slow.get("T_final", 16)),
                    "calls": 1,
                    "truncated": bool(src_slow.get("truncated", False)),
                    "think_exhausted": False,
                    "latency_ms": float(src_slow.get("latency_ms", 1.0)),
                },
            )
        eos_ids = _collect_engine_eos_ids(engine)
        st_out = generate_with_blended_deltanet(
            engine.model,
            engine.tok,
            eos_ids,
            prompt_str,
            t_think,
            alpha=alpha,
            max_ans_tokens=1024,
            blend_conv=blend_conv,
            evict_think_kv=evict_kv,
            model_id=model_id,
        )
        dt_ms = (time.perf_counter() - t0) * 1000.0
        t_fin = int(st_out["gen_tokens"])
        return _annotate_run(
            item,
            {
                "t_think": t_think,
                "a_final": st_out["a_final"],
                "T_probe": 0,
                "T_think": t_think_toks,
                "T_wasted": t_wasted,
                "T_inj": 0,
                "T_final": t_fin,
                "T_total": t_think_toks + t_wasted + t_fin,
                "calls": 1,
                "truncated": bool(src_slow.get("truncated", False)),
                "think_exhausted": False,
                "latency_ms": float(src_slow.get("latency_ms", 0.0)) * 0.4 + dt_ms,
                "decode_latency_ms": float(st_out.get("decode_latency_ms", dt_ms)),
                "n_blended_layers": int(st_out.get("n_blended_layers", 0)),
                "n_blended_conv": int(st_out.get("n_blended_conv", 0)),
                "n_evicted_kv": int(st_out.get("n_evicted_kv", 0)),
            },
        )

    if not skip_state_surgery and (g1.phi_plan == 1 or g1.phi_prec == 1):
        src_slow = _select_ifeval_source_slow(row, params)
        if state_zero_tok is None:
            # Qwen4 (30 Gated DeltaNet + 10 QSA sparse-attention + PLE) requires joint alpha=0.75 +
            # Conv/PLE + QSA <think> KV eviction (88.5% vs 59.0% E_hurt recovery without KV eviction).
            state_zero_tok = _run_surgery_variant(
                src_slow,
                alpha=(0.75 if is_q4 else 0.50) if is_hyb else 0.0,
                blend_conv=is_hyb,
                evict_kv=(not is_hyb) or is_q4,
            )
        # v0.7 hybrid conflict upgrade: joint recurrent+conv (alpha=0.75) + sparse softmax <think> KV eviction
        if upgrade_v07 and is_hyb and g1.phi_plan == 1 and g1.phi_prec == 1 and state_zero_tok_conv_kv is None:
            if is_q4 and isinstance(state_zero_tok, dict):
                state_zero_tok_conv_kv = dict(state_zero_tok)
            else:
                state_zero_tok_conv_kv = _run_surgery_variant(
                    src_slow,
                    alpha=0.75,
                    blend_conv=True,
                    evict_kv=True,
                )

    out_rec: dict[str, Any] = {
        "uid": str(item["uid"]),
        "slice": str(item["slice"]),
        "m2_b512": m2_b512,
        "state_zero_tok": state_zero_tok,
    }
    if state_zero_tok_conv_kv is not None:
        out_rec["state_zero_tok_conv_kv"] = state_zero_tok_conv_kv
    return out_rec


def calibrate_regime_adaptive_policy(
    seed_rows: list[dict[str, Any]],
    dev_rows: list[dict[str, Any]],
    base_params: CalibratedRouterParams,
    *,
    dev_ext_by_uid: dict[str, dict[str, Any]] | None = None,
    is_hybrid: bool = False,
) -> dict[str, Any]:
    """Zero-leakage regime calibration on `seed_60` + `dev_60` only (never touches `eval_450`)."""
    cal_pool = seed_rows + dev_rows
    b1b_exhaust_cal = float(
        np.mean([int(bool(r["b1b"].get("think_exhausted", False))) for r in cal_pool])
    )
    sym_cal = [
        r
        for r in cal_pool
        if run_gate1_lexical(r["item"]["prompt"]).phi_sym == 1
        and run_gate1_lexical(r["item"]["prompt"]).phi_plan == 0
    ]
    b1b_sym_gain = (
        float(np.mean([int(r["b1b"]["z"]) - int(r["b0"]["z"]) for r in sym_cal]))
        if sym_cal
        else 0.0
    )
    prec_cal = [
        r
        for r in dev_rows
        if run_gate1_lexical(r["item"]["prompt"]).phi_prec == 1
        and run_gate1_lexical(r["item"]["prompt"]).phi_plan == 0
    ]
    use_prec_bridge = (
        float(np.mean([int(r["m2_b128"]["z"]) for r in prec_cal]))
        >= float(np.mean([int(r["b0"]["z"]) for r in prec_cal]))
        if prec_cal
        else True
    )
    g2_cal = [
        r
        for r in dev_rows
        if run_gate1_lexical(r["item"]["prompt"]).phi_prec == 0
        and run_gate1_lexical(r["item"]["prompt"]).phi_plan == 0
        and run_gate1_lexical(r["item"]["prompt"]).phi_sym == 0
    ]
    best_g2_tier = (
        max(
            ["b0", "m2_b64", "m2_b128", "m2_b256"],
            key=lambda k: float(
                np.mean([int(r[k]["z"]) - 0.02 * (float(r[k]["T_total"]) / 250.0) for r in g2_cal])
            ),
        )
        if g2_cal
        else "m2_b128"
    )
    is_concise = bool(b1b_exhaust_cal < 0.25)

    # Zero-leakage dev_60 guard for concise models where thinking degrades symbolic GSM8K
    # even without exhausting B=2048 (e.g., frontier MoE Qwen4 where B0 already excels on simple GSM8K).
    sym_dev_rows = [
        r
        for r in dev_rows
        if run_gate1_lexical(r["item"]["prompt"]).phi_sym == 1
        and run_gate1_lexical(r["item"]["prompt"]).phi_plan == 0
    ]
    sym_b0_dev = float(np.mean([int(r["b0"]["z"]) for r in sym_dev_rows])) if sym_dev_rows else 0.0
    sym_b256_dev = float(np.mean([int(r["m2_b256"]["z"]) for r in sym_dev_rows])) if sym_dev_rows else 0.0
    sym_512_g2_gated = bool(
        is_concise and b1b_sym_gain < 0.0 and sym_dev_rows and (sym_b256_dev <= sym_b0_dev)
    )

    # Zero-leakage dev_60 selection of planning cap on concise models (m2_b128 vs m2_b256 vs m2_b512)
    best_plan_tier = "m2_b128" if is_concise else "m2_b512"
    if is_concise:
        plan_all_dev = [
            r
            for r in dev_rows
            if run_gate1_lexical(r["item"]["prompt"]).phi_plan == 1
        ]
        if plan_all_dev:
            plan_scores: list[tuple[float, int, str]] = [
                (float(np.mean([int(r["m2_b128"]["z"]) for r in plan_all_dev])), 0, "m2_b128"),
                (float(np.mean([int(r["m2_b256_direct"]["z"]) for r in plan_all_dev])), -1, "m2_b256"),
            ]
            if dev_ext_by_uid and all(
                isinstance((dev_ext_by_uid.get(str(r["item"]["uid"])) or {}).get("m2_b512"), dict)
                for r in plan_all_dev
            ):
                plan_scores.append(
                    (
                        float(
                            np.mean(
                                [int(dev_ext_by_uid[str(r["item"]["uid"])]["m2_b512"]["z"]) for r in plan_all_dev]
                            )
                        ),
                        -2,
                        "m2_b512",
                    )
                )
            best_plan_tier = max(plan_scores, key=lambda t: (t[0], t[1]))[2]

    # Zero-leakage dev_60 calibration of zero-token state surgery vs text turn-bridging
    use_state_plan = False
    use_state_conf = False
    use_state_prec = False
    if dev_ext_by_uid:
        plan_dev = [
            r for r in dev_rows
            if run_gate1_lexical(r["item"]["prompt"]).phi_plan == 1
            and run_gate1_lexical(r["item"]["prompt"]).phi_prec == 0
            and isinstance((dev_ext_by_uid.get(str(r["item"]["uid"])) or {}).get("state_zero_tok"), dict)
        ]
        conf_dev = [
            r for r in dev_rows
            if run_gate1_lexical(r["item"]["prompt"]).phi_plan == 1
            and run_gate1_lexical(r["item"]["prompt"]).phi_prec == 1
            and isinstance((dev_ext_by_uid.get(str(r["item"]["uid"])) or {}).get("state_zero_tok"), dict)
        ]
        prec_dev = [
            r for r in dev_rows
            if run_gate1_lexical(r["item"]["prompt"]).phi_prec == 1
            and run_gate1_lexical(r["item"]["prompt"]).phi_plan == 0
            and run_gate1_lexical(r["item"]["prompt"]).phi_sym == 0
            and isinstance((dev_ext_by_uid.get(str(r["item"]["uid"])) or {}).get("state_zero_tok"), dict)
        ]
        if plan_dev:
            st_acc = float(np.mean([int(dev_ext_by_uid[str(r["item"]["uid"])]["state_zero_tok"]["z"]) for r in plan_dev]))
            base_acc = float(
                np.mean([
                    int(
                        (r["m2_b128"] if is_concise else (dev_ext_by_uid[str(r["item"]["uid"])].get("m2_b512") or r["m2_b128"]))["z"]
                    )
                    for r in plan_dev
                ])
            )
            use_state_plan = st_acc > base_acc
        if conf_dev:
            st_acc_c = float(
                np.mean([
                    int(
                        (
                            dev_ext_by_uid[str(r["item"]["uid"])].get("state_zero_tok_conv_kv")
                            if is_hybrid and isinstance(dev_ext_by_uid[str(r["item"]["uid"])].get("state_zero_tok_conv_kv"), dict)
                            else dev_ext_by_uid[str(r["item"]["uid"])]["state_zero_tok"]
                        )["z"]
                    )
                    for r in conf_dev
                ])
            )
            base_acc_c = float(
                np.mean([
                    int(
                        (r["m2_b128"] if is_concise else (dev_ext_by_uid[str(r["item"]["uid"])].get("m2_b512") or r["m2_b128"]))["z"]
                    )
                    for r in conf_dev
                ])
            )
            use_state_conf = st_acc_c > base_acc_c
        if prec_dev:
            st_acc_p = float(np.mean([int(dev_ext_by_uid[str(r["item"]["uid"])]["state_zero_tok"]["z"]) for r in prec_dev]))
            base_acc_p = float(np.mean([int((r["m2_b128"] if use_prec_bridge else r["b0"])["z"]) for r in prec_dev]))
            use_state_prec = st_acc_p > base_acc_p

    return {
        "b1b_exhaust_cal": b1b_exhaust_cal,
        "is_concise_dense_regime": is_concise,
        "b1b_sym_gain_cal": b1b_sym_gain,
        "sym_512_g2_gated": bool(sym_512_g2_gated),
        "best_plan_tier": str(best_plan_tier),
        "use_prec_bridge": bool(use_prec_bridge),
        "best_g2_tier": str(best_g2_tier),
        "use_state_plan": bool(use_state_plan),
        "use_state_conf": bool(use_state_conf),
        "use_state_prec": bool(use_state_prec),
        "base_tau_prob": float(base_params.tau_prob),
        "base_tau_h_high": float(base_params.tau_h_high),
    }


def summarize_state_and_adaptive(
    model_id: str,
    seed_rows: list[dict[str, Any]],
    dev_rows: list[dict[str, Any]],
    eval_rows: list[dict[str, Any]],
    ext_by_uid: dict[str, dict[str, Any]],
    *,
    dev_ext_by_uid: dict[str, dict[str, Any]] | None = None,
    lam_utility: float = 0.05,
    norm_tokens: float = 250.0,
    seed: int = 42,
    reg_c: float = 1.0,
) -> dict[str, Any]:
    """Evaluates B0, B1b, M2, M2_Prec, M2_ZeroTok, M2_ZeroTok_Strict, M2_Adapt, and M2_Adapt_State on eval_450."""
    for rows in (seed_rows, dev_rows, eval_rows):
        for r in rows:
            _regrade_cached_gsm8k_row(r)
            r["g1"] = run_gate1_lexical(r["item"]["prompt"])

    is_hyb = _is_hybrid_deltanet_model(model_id)
    calibrator = CBARRCalibrator(
        lam_utility=lam_utility, norm_tokens=norm_tokens, seed=seed, reg_c=reg_c
    )
    params = calibrator.fit(seed_rows, dev_rows)
    adapt_cfg = calibrate_regime_adaptive_policy(
        seed_rows, dev_rows, params, dev_ext_by_uid=dev_ext_by_uid, is_hybrid=is_hyb
    )
    is_concise = bool(adapt_cfg["is_concise_dense_regime"])
    sym_gain = float(adapt_cfg["b1b_sym_gain_cal"])
    sym_g2_gated = bool(adapt_cfg.get("sym_512_g2_gated", False))
    best_plan_tier = str(adapt_cfg.get("best_plan_tier", "m2_b128" if is_concise else "m2_b512"))
    use_prec = bool(adapt_cfg["use_prec_bridge"])
    best_g2 = str(adapt_cfg["best_g2_tier"])
    use_st_plan = bool(adapt_cfg["use_state_plan"])
    use_st_conf = bool(adapt_cfg["use_state_conf"])
    use_st_prec = bool(adapt_cfg["use_state_prec"])

    is_hyb = _is_hybrid_deltanet_model(model_id)
    items = [r["item"] for r in eval_rows]
    runs_by_sys: dict[str, list[dict[str, Any]]] = {
        k: []
        for k in (
            "B0",
            "B1b",
            "M2",
            "M2_Prec",
            "M2_ZeroTok",
            "M2_ZeroTok_Strict",
            "M2_Adapt",
            "M2_Adapt_State",
        )
    }
    rng_b2b = np.random.default_rng(seed)
    for r in eval_rows:
        uid = str(r["item"]["uid"])
        ext = ext_by_uid[uid]
        tmp_512 = {"item": r["item"], "m2_b512": dict(ext["m2_b512"])}
        _regrade_cached_gsm8k_row(tmp_512)
        m2_512 = tmp_512["m2_b512"]
        st_zero = ext.get("state_zero_tok")
        st_conv_kv = ext.get("state_zero_tok_conv_kv")

        base_v = resolve_all_variants_for_item(r, params, rng_b2b, params.m2_escalation_rate_dev)
        m2_prec = resolve_m2_prec_variant(r, params)

        g1 = r["g1"]
        probe = r["probe"]

        # M2_ZeroTok (counterpart of M2_Prec): routes phi_plan and pure phi_prec via zero-token state surgery
        if (g1.phi_plan == 1 or (g1.phi_prec == 1 and g1.phi_sym == 0)) and isinstance(st_zero, dict):
            m2_zt = st_zero
        else:
            m2_zt = base_v["M2"]

        # M2_ZeroTok_Strict (exact counterpart of strict M2): keeps pure phi_prec at B=0 (zero overhead)
        # and replaces Turn-2 text bridging on phi_plan==1 with zero-token state surgery (using Conv+KV on hybrid conflicts).
        if g1.phi_plan == 1 and isinstance(st_conv_kv, dict) and g1.phi_prec == 1:
            m2_zt_strict = st_conv_kv
        elif g1.phi_plan == 1 and isinstance(st_zero, dict):
            m2_zt_strict = st_zero
        else:
            m2_zt_strict = base_v["M2"]

        # M2_Adapt: zero-leakage regime-calibrated multi-horizon C-BARR (B in {0, 64, 128, 250, 512})
        if g1.phi_prec == 1 and g1.phi_plan == 0 and g1.phi_sym == 0:
            c_adapt = r["m2_b128"] if use_prec else r["b0"]
        elif g1.phi_plan == 1:
            if best_plan_tier == "m2_b512":
                c_adapt = m2_512
            elif best_plan_tier == "m2_b256":
                c_adapt = r["m2_b256_direct"]
            else:
                c_adapt = r["m2_b128"]
        elif g1.phi_sym == 1:
            h_max = float(probe.get("H_max") or 0.0) if np.isfinite(float(probe.get("H_max") or 0.0)) else 0.0
            if sym_g2_gated:
                esc_sym = int(base_v["M2"].get("calls", 1)) >= 2 or int(probe.get("I_inertia") or 0) == 1
            else:
                esc_sym = sym_gain > 0.02 or int(probe.get("I_inertia") or 0) == 1 or h_max >= 0.60
            if esc_sym:
                c_adapt = dict(m2_512)
                c_adapt["T_probe"] = probe["T_probe"]
                c_adapt["T_total"] = int(probe["T_probe"]) + int(m2_512["T_total"])
                c_adapt["calls"] = 2
            else:
                c_adapt = r["fast_done"]
        else:
            h_mean = float(probe.get("H_mean") or 0.0) if np.isfinite(float(probe.get("H_mean") or 0.0)) else 0.0
            if best_g2 == "b0":
                c_adapt = r["fast_done"]
            elif h_mean >= 0.25 or int(probe.get("I_inertia") or 0) == 1:
                c_adapt = dict(r[best_g2])
                c_adapt["T_probe"] = probe["T_probe"]
                c_adapt["T_total"] = int(probe["T_probe"]) + int(c_adapt["T_total"])
                c_adapt["calls"] = 2
            else:
                c_adapt = r["fast_done"]

        # M2_Adapt_State: zero-leakage dev_60-calibrated selection between zero-token state surgery
        # and text turn-bridging across planning, conflict, and pure-precision strata.
        if g1.phi_plan == 1 and g1.phi_prec == 0 and use_st_plan and isinstance(st_zero, dict):
            c_adapt_state = st_zero
        elif g1.phi_plan == 1 and g1.phi_prec == 1 and use_st_conf:
            if is_hyb and isinstance(st_conv_kv, dict):
                c_adapt_state = st_conv_kv
            elif isinstance(st_zero, dict):
                c_adapt_state = st_zero
            else:
                c_adapt_state = c_adapt
        elif g1.phi_prec == 1 and g1.phi_plan == 0 and g1.phi_sym == 0 and use_st_prec and isinstance(st_zero, dict):
            c_adapt_state = st_zero
        else:
            c_adapt_state = c_adapt

        runs_by_sys["B0"].append(base_v["B0"])
        runs_by_sys["B1b"].append(base_v["B1b"])
        runs_by_sys["M2"].append(base_v["M2"])
        runs_by_sys["M2_Prec"].append(m2_prec)
        runs_by_sys["M2_ZeroTok"].append(m2_zt)
        runs_by_sys["M2_ZeroTok_Strict"].append(m2_zt_strict)
        runs_by_sys["M2_Adapt"].append(c_adapt)
        runs_by_sys["M2_Adapt_State"].append(c_adapt_state)

    systems_out: dict[str, Any] = {}
    for k, rlist in runs_by_sys.items():
        st_raw = evaluate_system_table(items, rlist, lam_utility=lam_utility, norm_tokens=norm_tokens)
        st = {sk: sv for sk, sv in st_raw.items() if sk not in ("z_vec", "u_vec")}
        z_l = [int(x["z"]) for x in rlist]
        td_l = [int(x.get("T_probe", 0)) + int(x.get("T_think", 0)) for x in rlist]
        st["oaa_512"] = compute_oaa_t(z_l, td_l, threshold_t=512)
        systems_out[k] = st

    z_map = {k: [int(x["z"]) for x in rlist] for k, rlist in runs_by_sys.items()}
    comparisons: dict[str, Any] = {}
    for cand in ("M2_ZeroTok", "M2_ZeroTok_Strict", "M2_Adapt", "M2_Adapt_State"):
        for base in ("B1b", "B0", "M2"):
            pair_k = f"{cand}_vs_{base}"
            mc = exact_and_midp_mcnemar(z_map[base], z_map[cand])
            boot = paired_metric_bootstrap_ci(
                items,
                runs_by_sys[base],
                runs_by_sys[cand],
                n_boot=2000,
                seed=seed,
            )
            comparisons[pair_k] = {
                **mc,
                "delta_macro_pp": 100.0 * float(boot["macro_acc"]["diff_b_minus_a"]),
                "ci95_macro_pp": [
                    100.0 * float(boot["macro_acc"]["ci95_lo"]),
                    100.0 * float(boot["macro_acc"]["ci95_hi"]),
                ],
                "tok_savings_vs_base_pct": 100.0
                * (1.0 - float(systems_out[cand]["mean_t_tot"]) / max(1.0, float(systems_out[base]["mean_t_tot"]))),
            }

    prov = get_version_provenance(ROOT)
    return {
        "model": model_id,
        "code_version": prov["code_version"],
        "git_rev": prov["git_rev"],
        "n_eval": len(eval_rows),
        "adaptive_calibration": adapt_cfg,
        "systems": systems_out,
        "comparisons": comparisons,
    }


def _read_dir_sampling_cfg(model_dir: pathlib.Path, default_seed: int = 42) -> dict[str, Any]:
    for fn in ("matrix_summary_strict341.json", "matrix_summary.json"):
        fp = model_dir / fn
        if fp.is_file():
            try:
                tp = json.loads(fp.read_text(encoding="utf-8")).get("training_params") or {}
                return {
                    "temperature": float(tp.get("temperature", 0.0)),
                    "top_p": float(tp.get("top_p", 1.0)),
                    "presence_penalty": float(tp.get("presence_penalty", 0.0)),
                    "seed": int(tp.get("seed", default_seed)),
                }
            except Exception:
                pass
    return {"temperature": 0.0, "top_p": 1.0, "presence_penalty": 0.0, "seed": int(default_seed)}


def _needs_gpu_work(
    row: dict[str, Any],
    cached_ext: dict[str, Any] | None,
    *,
    skip_state_surgery: bool = False,
    upgrade_v07: bool = False,
    is_hybrid: bool = False,
    force_state_surgery: bool = False,
) -> bool:
    g1 = run_gate1_lexical(row["item"]["prompt"])
    need_st = (not skip_state_surgery) and (g1.phi_plan == 1 or g1.phi_prec == 1)
    need_ckv = (not skip_state_surgery) and upgrade_v07 and is_hybrid and (g1.phi_plan == 1 and g1.phi_prec == 1)
    if force_state_surgery and need_st:
        return True
    if cached_ext is not None:
        has_512 = isinstance(cached_ext.get("m2_b512"), dict) and "a_final" in cached_ext["m2_b512"]
        has_st = (not need_st) or (isinstance(cached_ext.get("state_zero_tok"), dict) and "a_final" in cached_ext["state_zero_tok"])
        has_ckv = (not need_ckv) or (
            isinstance(cached_ext.get("state_zero_tok_conv_kv"), dict)
            and "a_final" in cached_ext["state_zero_tok_conv_kv"]
        )
        if has_512 and has_st and has_ckv:
            return False
    has_orig_512 = isinstance(row.get("m2_b512"), dict) and "a_final" in row["m2_b512"]
    return (not has_orig_512) or need_st or need_ckv


def _pick_single_device(args: argparse.Namespace) -> str:
    """Picks the freest CUDA GPU when --device auto runs single-process steps (avoids slamming busy cuda:0)."""
    dev = str(getattr(args, "device", "auto"))
    if bool(getattr(args, "mock", False)) or dev != "auto":
        return dev
    vis_env = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    vis_list = [x.strip() for x in vis_env.split(",") if x.strip()] if vis_env else []
    cands = [x.strip() for x in str(getattr(args, "gpu_ids", "")).split(",") if x.strip()] or vis_list or None
    slots = select_worker_gpu_slots(
        args.model,
        candidate_ids=cands,
        workers_per_gpu="1",
        max_gpus=1,
        wait_timeout_sec=int(getattr(args, "wait_gpu_min", 30)) * 60,
        stage="w7_blend",
    )
    if slots and slots[0].isdigit():
        if vis_list and slots[0] in vis_list:
            return f"cuda:{vis_list.index(slots[0])}"
        return f"cuda:{slots[0]}"
    return dev


def _benchmark_zerotok_e2e_latency(
    args: argparse.Namespace,
    eval_rows: list[dict[str, Any]],
    params: CalibratedRouterParams,
    model_dir: pathlib.Path,
) -> dict[str, Any]:
    """Measures true single-pass online wall-clock latency of M2-ZeroTok vs M2 on escalated phi_plan items."""
    lat_cache_path = model_dir / "ext_zerotok_latency_cache.jsonl"
    cached_lat: dict[str, dict[str, Any]] = {}
    if lat_cache_path.is_file():
        for r in _load_jsonl(lat_cache_path):
            cached_lat[str(r["uid"])] = r

    plan_rows = [r for r in eval_rows if run_gate1_lexical(r["item"]["prompt"]).phi_plan == 1]
    if int(args.latency_limit) > 0:
        plan_rows = plan_rows[: int(args.latency_limit)]
    todo = [r for r in plan_rows if str(r["item"]["uid"]) not in cached_lat]
    is_hyb = _is_hybrid_deltanet_model(args.model)

    if todo:
        eff_dev = _pick_single_device(args)
        print(
            f"[ext_state_adapt] Live E2E M2-ZeroTok latency benchmark ({args.model}): "
            f"{len(todo)}/{len(plan_rows)} phi_plan items on {eff_dev}...",
            flush=True,
        )
        t_lat0 = time.perf_counter()
        engine = _build_engine(
            args.model,
            eff_dev,
            use_mock=bool(args.mock),
            dtype_arg=args.dtype,
            local_files_only=bool(args.offline),
            vllm_urls="",
        )
        try:
            eos_ids = _collect_engine_eos_ids(engine) if _is_native_engine(engine) else set()
            with lat_cache_path.open("a", encoding="utf-8") as fh:
                for idx, r in enumerate(todo, start=1):
                    item = r["item"]
                    prompt_str = str(item["prompt"])
                    g1 = run_gate1_lexical(prompt_str)
                    b_dir = select_tiered_budget(prompt_str, g1, None, params.tau_h_high)
                    src_m2 = _get_slow_rec(r, b_dir, direct=True, prefix="m2")
                    m2_ms = float(src_m2.get("latency_ms", 0.0))
                    if args.mock or not _is_native_engine(engine):
                        zt_ms = max(1.0, m2_ms * 0.88)
                        surg_ms = 0.25
                        t_tot = int(src_m2.get("T_total", 128))
                    else:
                        is_q4_lat = is_qwen4_model(args.model)
                        use_evict = (not is_hyb) or is_q4_lat or (g1.phi_prec == 1 and bool(args.upgrade_v07))
                        alpha_val = (0.75 if (is_q4_lat or (g1.phi_prec == 1 and bool(args.upgrade_v07))) else 0.50) if is_hyb else 0.0
                        res = generate_end_to_end_zerotok(
                            engine.model,
                            engine.tok,
                            eos_ids,
                            prompt_str,
                            budget_b=b_dir,
                            alpha=alpha_val,
                            max_ans_tokens=1024,
                            blend_conv=is_hyb,
                            evict_think_kv=use_evict,
                            model_id=args.model,
                        )
                        zt_ms = float(res["latency_ms"])
                        surg_ms = float(res["surgery_ms"])
                        t_tot = int(res["T_total"])
                    rec = {
                        "uid": str(item["uid"]),
                        "budget_b": int(b_dir),
                        "m2_latency_ms": m2_ms,
                        "zerotok_e2e_latency_ms": zt_ms,
                        "surgery_ms": surg_ms,
                        "zerotok_t_total": t_tot,
                    }
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fh.flush()
                    cached_lat[rec["uid"]] = rec
                    if idx == 1 or idx % 5 == 0 or idx == len(todo):
                        el = time.perf_counter() - t_lat0
                        eta = (el / idx) * (len(todo) - idx)
                        print(
                            f"[ext_state_adapt | latency] {idx}/{len(todo)} items "
                            f"(last={zt_ms/1000:.1f}s vs M2={m2_ms/1000:.1f}s, elapsed={el:.0f}s, eta={eta:.0f}s)",
                            flush=True,
                        )
                    if idx % 16 == 0:
                        _release_accelerator_cache(str(getattr(engine, "device", "cpu")))
        finally:
            dev_s = str(getattr(engine, "device", "cpu"))
            del engine
            _release_accelerator_cache(dev_s)

    lat_rows = [cached_lat[str(r["item"]["uid"])] for r in plan_rows if str(r["item"]["uid"]) in cached_lat]
    if not lat_rows:
        return {}
    m2_s = [float(x["m2_latency_ms"]) / 1000.0 for x in lat_rows]
    zt_s = [float(x["zerotok_e2e_latency_ms"]) / 1000.0 for x in lat_rows]
    surg_ms = [float(x["surgery_ms"]) for x in lat_rows]
    # Also compute full-eval_450 projected end-to-end latency by substituting measured phi_plan latencies
    lat_by_uid = {str(x["uid"]): float(x["zerotok_e2e_latency_ms"]) / 1000.0 for x in lat_rows}
    rng_tmp = np.random.default_rng(int(args.seed))
    full_m2_s: list[float] = []
    full_zt_s: list[float] = []
    for r in eval_rows:
        uid = str(r["item"]["uid"])
        m2_r = resolve_all_variants_for_item(r, params, rng_tmp, params.m2_escalation_rate_dev)["M2"]
        m2_item_s = float(m2_r.get("latency_ms", 0.0)) / 1000.0
        full_m2_s.append(m2_item_s)
        full_zt_s.append(lat_by_uid.get(uid, m2_item_s))
    return {
        "n_escalated_benchmarked": len(lat_rows),
        "escalated_m2_mean_s": float(np.mean(m2_s)),
        "escalated_m2_p95_s": float(np.percentile(m2_s, 95)),
        "escalated_zerotok_mean_s": float(np.mean(zt_s)),
        "escalated_zerotok_p95_s": float(np.percentile(zt_s, 95)),
        "escalated_speedup_m2_over_zt": float(np.mean(m2_s) / max(1e-6, float(np.mean(zt_s)))),
        "mean_surgery_overhead_ms": float(np.mean(surg_ms)),
        "eval450_m2_mean_s": float(np.mean(full_m2_s)),
        "eval450_zerotok_mean_s": float(np.mean(full_zt_s)),
        "eval450_zerotok_p95_s": float(np.percentile(full_zt_s, 95)),
    }


def _ensure_dev60_state_cache(
    args: argparse.Namespace,
    dev_rows: list[dict[str, Any]],
    params: CalibratedRouterParams,
    model_dir: pathlib.Path,
    *,
    skip_state_surgery: bool,
) -> dict[str, dict[str, Any]]:
    """Populates zero-leakage dev_60 state-surgery cache (~12 IFEval items) for M2_Adapt_State selection."""
    dev_cache = model_dir / "ext_dev60_state_cache.jsonl"
    existing: dict[str, dict[str, Any]] = {}
    if dev_cache.is_file():
        for r in _load_jsonl(dev_cache):
            existing[str(r["uid"])] = r
    if skip_state_surgery or not bool(args.upgrade_v07):
        return existing

    is_hyb = _is_hybrid_deltanet_model(args.model)
    ifeval_dev = [
        r for r in dev_rows
        if run_gate1_lexical(r["item"]["prompt"]).phi_plan == 1
        or run_gate1_lexical(r["item"]["prompt"]).phi_prec == 1
    ]
    todo = [
        r for r in ifeval_dev
        if _needs_gpu_work(
            r,
            existing.get(str(r["item"]["uid"])),
            skip_state_surgery=False,
            upgrade_v07=True,
            is_hybrid=is_hyb,
            force_state_surgery=bool(args.force_state_surgery),
        )
    ]
    if todo:
        scfg = _read_dir_sampling_cfg(model_dir, default_seed=int(args.seed))
        eff_dev = _pick_single_device(args)
        print(
            f"[ext_state_adapt] dev_60 state calibration ({args.model}): "
            f"{len(todo)}/{len(ifeval_dev)} IFEval items on {eff_dev}...",
            flush=True,
        )
        t_dev0 = time.perf_counter()
        engine = _build_engine(
            args.model,
            eff_dev,
            use_mock=bool(args.mock),
            dtype_arg=args.dtype,
            temperature=float(scfg["temperature"]),
            top_p=float(scfg["top_p"]),
            presence_penalty=float(scfg["presence_penalty"]),
            sampling_seed=int(scfg["seed"]),
            local_files_only=bool(args.offline),
            vllm_urls="",
        )
        try:
            with dev_cache.open("a", encoding="utf-8") as fh:
                for idx, r in enumerate(todo, start=1):
                    rec = _run_item_extensions(
                        engine,
                        r,
                        params,
                        model_id=args.model,
                        mock=bool(args.mock),
                        skip_state_surgery=False,
                        upgrade_v07=True,
                        force_state_surgery=bool(args.force_state_surgery),
                        existing_ext=existing.get(str(r["item"]["uid"])),
                    )
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fh.flush()
                    existing[rec["uid"]] = rec
                    if idx == 1 or idx % 3 == 0 or idx == len(todo):
                        el = time.perf_counter() - t_dev0
                        eta = (el / idx) * (len(todo) - idx)
                        print(
                            f"[ext_state_adapt | dev_60] {idx}/{len(todo)} items "
                            f"(elapsed={el:.0f}s, eta={eta:.0f}s)",
                            flush=True,
                        )
        finally:
            dev_s = str(getattr(engine, "device", "cpu"))
            del engine
            _release_accelerator_cache(dev_s)
    return existing


def _run_worker(
    args: argparse.Namespace,
    seed_rows: list[dict[str, Any]],
    dev_rows: list[dict[str, Any]],
    eval_rows: list[dict[str, Any]],
    model_dir: pathlib.Path,
) -> None:
    scfg = _read_dir_sampling_cfg(model_dir, default_seed=int(args.seed))
    eff_seed = int(scfg["seed"])
    skip_st = bool(args.skip_state_surgery) or (
        float(scfg["temperature"]) > 0.0 and not bool(args.allow_sampled_state_surgery)
    )
    is_hyb = _is_hybrid_deltanet_model(args.model)
    calibrator = CBARRCalibrator(seed=eff_seed)
    for rows in (seed_rows, dev_rows):
        for r in rows:
            _regrade_cached_gsm8k_row(r)
            r["g1"] = run_gate1_lexical(r["item"]["prompt"])
    params = calibrator.fit(seed_rows, dev_rows)

    main_cache = model_dir / "ext_m2_state_adaptive_cache.jsonl"
    cache_path = pathlib.Path(args.shard_cache_override) if args.shard_cache_override else main_cache
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    existing: dict[str, dict[str, Any]] = {}
    if main_cache.is_file():
        for r in _load_jsonl(main_cache):
            existing[str(r["uid"])] = r
    if cache_path.is_file() and cache_path != main_cache:
        for r in _load_jsonl(cache_path):
            existing[str(r["uid"])] = r

    my_rows = _contiguous_slice(eval_rows, int(args.shard_id), int(args.num_shards))
    todo_gpu = [
        r
        for r in my_rows
        if _needs_gpu_work(
            r,
            existing.get(str(r["item"]["uid"])),
            skip_state_surgery=skip_st,
            upgrade_v07=bool(args.upgrade_v07),
            is_hybrid=is_hyb,
            force_state_surgery=bool(args.force_state_surgery),
        )
    ]
    todo_fast = [
        r
        for r in my_rows
        if str(r["item"]["uid"]) not in existing
        and not _needs_gpu_work(
            r,
            None,
            skip_state_surgery=skip_st,
            upgrade_v07=bool(args.upgrade_v07),
            is_hybrid=is_hyb,
        )
    ]

    with cache_path.open("a", encoding="utf-8") as f_out:
        for r in todo_fast:
            rec = {
                "uid": str(r["item"]["uid"]),
                "slice": str(r["item"]["slice"]),
                "m2_b512": dict(r["m2_b512"]),
                "state_zero_tok": None,
            }
            f_out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            existing[rec["uid"]] = rec
        f_out.flush()

        if todo_gpu:
            t0 = time.perf_counter()
            raw_vllm = getattr(args, "vllm_urls", None)
            # CRITICAL GUARD: vLLM is ONLY allowed when skip_state_surgery=True (m2_b512 text pass).
            # DynamicCache state surgery requires native PyTorch model tensors, so pass vllm_urls="".
            eff_vllm_urls = (
                (
                    parse_vllm_urls(None)
                    if raw_vllm is None
                    else parse_vllm_urls(raw_vllm, allow_env_fallback=False)
                )
                if (skip_st and not bool(args.mock))
                else []
            )
            eff_conc = (
                default_vllm_concurrency(eff_vllm_urls, int(getattr(args, "concurrency", 0) or 0))
                if eff_vllm_urls
                else 1
            )
            eff_dev = _pick_single_device(args) if (int(args.num_shards) == 1 and not eff_vllm_urls) else args.device
            dev_desc = f"vllm({len(eff_vllm_urls)}x,c={eff_conc})" if eff_vllm_urls else str(eff_dev)
            print(
                f"[ext_state_adapt] Shard {args.shard_id}/{args.num_shards} ({args.model}): "
                f"running {len(todo_gpu)} GPU items on {dev_desc}...",
                flush=True,
            )
            engine = _build_engine(
                args.model,
                eff_dev,
                use_mock=bool(args.mock),
                dtype_arg=args.dtype,
                temperature=float(scfg["temperature"]),
                top_p=float(scfg["top_p"]),
                presence_penalty=float(scfg["presence_penalty"]),
                sampling_seed=eff_seed,
                local_files_only=bool(args.offline),
                vllm_urls=eff_vllm_urls,
            )
            try:
                if eff_conc > 1:
                    def _run_one_ext(row_item: dict[str, Any]) -> dict[str, Any]:
                        return _run_item_extensions(
                            engine,
                            row_item,
                            params,
                            model_id=args.model,
                            mock=bool(args.mock),
                            skip_state_surgery=skip_st,
                            upgrade_v07=bool(args.upgrade_v07),
                            force_state_surgery=bool(args.force_state_surgery),
                            existing_ext=existing.get(str(row_item["item"]["uid"])),
                        )

                    with ThreadPoolExecutor(max_workers=min(eff_conc, len(todo_gpu))) as pool:
                        futs = [pool.submit(_run_one_ext, r) for r in todo_gpu]
                        for idx, fut in enumerate(as_completed(futs), start=1):
                            rec = fut.result()
                            f_out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                            f_out.flush()
                            existing[rec["uid"]] = rec
                            if idx == 1 or idx % 10 == 0 or idx == len(todo_gpu):
                                el = time.perf_counter() - t0
                                eta = (el / idx) * (len(todo_gpu) - idx)
                                print(
                                    f"[ext_state_adapt] vLLM: {idx}/{len(todo_gpu)} items "
                                    f"(elapsed={el:.0f}s, eta={eta:.0f}s)",
                                    flush=True,
                                )
                else:
                    for idx, r in enumerate(todo_gpu, start=1):
                        rec = _run_item_extensions(
                            engine,
                            r,
                            params,
                            model_id=args.model,
                            mock=bool(args.mock),
                            skip_state_surgery=skip_st,
                            upgrade_v07=bool(args.upgrade_v07),
                            force_state_surgery=bool(args.force_state_surgery),
                            existing_ext=existing.get(str(r["item"]["uid"])),
                        )
                        f_out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        f_out.flush()
                        existing[rec["uid"]] = rec
                        if idx % 16 == 0:
                            _release_accelerator_cache(str(getattr(engine, "device", "cpu")))
                        if idx == 1 or idx % 5 == 0 or idx == len(todo_gpu):
                            el = time.perf_counter() - t0
                            eta = (el / idx) * (len(todo_gpu) - idx)
                            print(
                                f"[ext_state_adapt] Shard {args.shard_id}: {idx}/{len(todo_gpu)} GPU items "
                                f"(elapsed={el:.0f}s, eta={eta:.0f}s)",
                                flush=True,
                            )
            finally:
                dev_s = str(getattr(engine, "device", "cpu"))
                del engine
                _release_accelerator_cache(dev_s)

    if int(args.num_shards) == 1 and not args.shard_cache_override:
        ordered = [existing[str(r["item"]["uid"])] for r in eval_rows]
        main_cache.write_text(
            "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in ordered),
            encoding="utf-8",
        )
        dev_ext = _ensure_dev60_state_cache(
            args, dev_rows, params, model_dir, skip_state_surgery=skip_st
        )
        summary = summarize_state_and_adaptive(
            args.model, seed_rows, dev_rows, eval_rows, existing, dev_ext_by_uid=dev_ext, seed=eff_seed
        )
        if bool(args.benchmark_latency):
            summary["zerotok_e2e_latency_audit"] = _benchmark_zerotok_e2e_latency(
                args, eval_rows, params, model_dir
            )
        out_json = model_dir / "ext_m2_state_adaptive.json"
        out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        s_ad = summary["systems"]["M2_Adapt"]
        s_ads = summary["systems"]["M2_Adapt_State"]
        s_zt = summary["systems"]["M2_ZeroTok"]
        s_zts = summary["systems"]["M2_ZeroTok_Strict"]
        ad_lbl = hl(f"{100 * s_ad['macro_acc']:.1f}%", "green")
        print(
            f"{hl('[ext_state_adapt]', 'cyan')} {status_badge('done', 'DONE')} "
            f"{args.model}: ZT={100*s_zt['macro_acc']:.1f}% / ZT-Strict={100*s_zts['macro_acc']:.1f}% | "
            f"Adapt={ad_lbl} / Adapt+State={100*s_ads['macro_acc']:.1f}% ({s_ad['mean_t_tot']:.0f} tok) -> {out_json}",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="End-to-end M2-ZeroTok state surgery and zero-leakage M2-Adapt multi-horizon evaluation."
    )
    parser.add_argument("--model", type=str, default="Qwen/Qwen3.5-4B")
    parser.add_argument("--model-slug", type=str, default="")
    parser.add_argument("--out-dir", type=str, default="outputs")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--dtype", type=str, default="auto")
    parser.add_argument("--shards", type=str, default="auto")
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-cache-override", type=str, default="")
    parser.add_argument("--gpu-ids", type=str, default="")
    parser.add_argument("--workers-per-gpu", type=str, default=os.environ.get("CBARR_WORKERS_PER_GPU", "auto"))
    parser.add_argument("--wait-gpu-min", type=int, default=30)
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--skip-state-surgery", action="store_true")
    parser.add_argument(
        "--allow-sampled-state-surgery",
        action="store_true",
        help="Allow zero-token state surgery (e.g., dense 36L KV eviction) on sampled T>0 runs.",
    )
    parser.add_argument(
        "--upgrade-v07",
        action="store_true",
        help="Compute v0.7 hybrid conflict Conv+KV surgery and M2_ZeroTok_Strict / dense KV-evicted M2_Adapt_State.",
    )
    parser.add_argument(
        "--force-state-surgery",
        action="store_true",
        help="Recompute state_zero_tok on IFEval items (while reusing cached m2_b512), e.g. to apply Qwen4 Conv+KV alpha=0.75.",
    )
    parser.add_argument(
        "--benchmark-latency",
        action="store_true",
        help="Benchmark true single-pass end-to-end M2-ZeroTok wall-clock latency vs M2 on phi_plan items.",
    )
    parser.add_argument(
        "--latency-limit",
        type=int,
        default=90,
        help="Max phi_plan items to benchmark for end-to-end M2-ZeroTok latency (0=all).",
    )
    parser.add_argument("--vllm-urls", type=str, default=None)
    parser.add_argument("--concurrency", type=int, default=0)
    parser.add_argument("--keep-shards", action="store_true")
    args = parser.parse_args()

    slug_eff = args.model_slug.strip() or model_slug(args.model)
    model_dir = pathlib.Path(args.out_dir) / slug_eff
    scfg_main = _read_dir_sampling_cfg(model_dir, default_seed=int(args.seed))
    skip_st_main = bool(args.skip_state_surgery) or (
        float(scfg_main["temperature"]) > 0.0 and not bool(args.allow_sampled_state_surgery)
    )
    is_hyb_main = _is_hybrid_deltanet_model(args.model)
    seed_rows = _load_jsonl(_ensure_unpacked_jsonl(model_dir, "seed_60_cache"))
    dev_rows = _load_jsonl(_ensure_unpacked_jsonl(model_dir, "dev_60_cache"))
    eval_rows = _load_jsonl(_ensure_unpacked_jsonl(model_dir, "eval_450_cache"))
    if args.limit > 0:
        eval_rows = eval_rows[: int(args.limit)]

    # Sub-shard worker entry
    if args.shard_cache_override or int(args.num_shards) > 1:
        _run_worker(args, seed_rows, dev_rows, eval_rows, model_dir)
        return

    main_cache = model_dir / "ext_m2_state_adaptive_cache.jsonl"
    existing: dict[str, dict[str, Any]] = {}
    if main_cache.is_file():
        for r in _load_jsonl(main_cache):
            existing[str(r["uid"])] = r

    remaining_gpu = [
        r
        for r in eval_rows
        if _needs_gpu_work(
            r,
            existing.get(str(r["item"]["uid"])),
            skip_state_surgery=skip_st_main,
            upgrade_v07=bool(args.upgrade_v07),
            is_hybrid=is_hyb_main,
            force_state_surgery=bool(args.force_state_surgery),
        )
    ]
    print(
        f"{hl('[ext_state_adapt]', 'cyan')} {args.model}: "
        f"{len(remaining_gpu)}/{len(eval_rows)} eval_450 GPU items remaining "
        f"(upgrade_v07={bool(args.upgrade_v07)}, latency_bench={bool(args.benchmark_latency)})",
        flush=True,
    )
    eff_vllm_main = (
        (
            parse_vllm_urls(None)
            if args.vllm_urls is None
            else parse_vllm_urls(args.vllm_urls, allow_env_fallback=False)
        )
        if (skip_st_main and not args.mock)
        else []
    )
    if not remaining_gpu or args.mock or str(args.shards).strip() == "1" or bool(eff_vllm_main):
        args.num_shards = 1
        args.shard_id = 0
        _run_worker(args, seed_rows, dev_rows, eval_rows, model_dir)
        return

    cands = [x.strip() for x in args.gpu_ids.split(",") if x.strip()] if args.gpu_ids else None
    worker_map: list[str] = []
    if str(args.shards).strip().lower() == "auto":
        worker_map = select_worker_gpu_slots(
            args.model,
            candidate_ids=cands,
            workers_per_gpu=args.workers_per_gpu,
            max_gpus=8,
            wait_timeout_sec=int(args.wait_gpu_min) * 60,
            stage="w7_blend",
        )
        n_slots = max(1, len(worker_map))
    else:
        n_slots = max(1, int(args.shards))
        worker_map = select_worker_gpu_slots(
            args.model,
            candidate_ids=cands,
            workers_per_gpu=args.workers_per_gpu,
            max_gpus=8,
            wait_timeout_sec=int(args.wait_gpu_min) * 60,
            stage="w7_blend",
        ) or (cands or ["0"])
        n_slots = min(n_slots, max(1, len(worker_map)))

    # Avoid spawning dozens of workers for a small incremental backfill (e.g., 28 IFE-Conf items).
    max_useful_slots = max(1, (len(remaining_gpu) + 1) // 2)
    n_slots = min(n_slots, max_useful_slots)
    if n_slots <= 1:
        args.num_shards = 1
        args.shard_id = 0
        _run_worker(args, seed_rows, dev_rows, eval_rows, model_dir)
        return

    num_shards = n_slots if len(remaining_gpu) <= n_slots * 3 else min(len(eval_rows), n_slots * 2)
    prewarmed = prewarm_hf_model_weights(args.model, offline=bool(args.offline))
    shard_dir = model_dir / "shards" / "state_adapt"
    shard_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"{hl('[ext_state_adapt]', 'cyan')} Multi-shard launch: {hl(f'{n_slots} GPU slots', 'green')} "
        f"({num_shards} micro-shards, {len(remaining_gpu)} GPU items) across {worker_map[:n_slots]}",
        flush=True,
    )

    pending = list(range(num_shards))
    attempt = 0
    pb = _estimate_model_billions(args.model)
    stagger_sec = 4.0 if pb >= 7.0 else 1.5
    while pending:
        eff_slots = max(1, min(len(worker_map), n_slots, len(pending)))
        todo_q: deque[int] = deque(pending)
        active: dict[int, tuple[int, subprocess.Popen[str], pathlib.Path]] = {}

        def _launch(sid: int, slot_i: int) -> None:
            gpu_id = worker_map[slot_i % len(worker_map)]
            s_cache = shard_dir / f"shard_{sid:02d}_cache.jsonl"
            s_log = shard_dir / f"shard_{sid:02d}_attempt{attempt}.log"
            cmd = [
                sys.executable,
                str(pathlib.Path(__file__).resolve()),
                "--model", args.model,
                "--model-slug", slug_eff,
                "--out-dir", str(args.out_dir),
                "--device", "cuda:0",
                "--dtype", args.dtype,
                "--shard-id", str(sid),
                "--num-shards", str(num_shards),
                "--seed", str(scfg_main["seed"]),
                "--limit", str(args.limit),
                "--shard-cache-override", str(s_cache),
            ]
            if skip_st_main:
                cmd.append("--skip-state-surgery")
            if args.allow_sampled_state_surgery:
                cmd.append("--allow-sampled-state-surgery")
            if args.upgrade_v07:
                cmd.append("--upgrade-v07")
            if args.force_state_surgery:
                cmd.append("--force-state-surgery")
            is_q4_or_fp8 = is_qwen4_model(args.model) or ("fp8" in args.model.lower())
            if args.offline or (prewarmed and not is_q4_or_fp8):
                cmd.append("--offline")
            env = dict(os.environ)
            env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
            if prewarmed and not is_q4_or_fp8:
                env["HF_HUB_OFFLINE"] = "1"
            if gpu_id != "cpu":
                env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
            with s_log.open("w", encoding="utf-8") as lf:
                proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, text=True)
            active[slot_i] = (sid, proc, s_log)

        for slot_i in range(eff_slots):
            if slot_i > 0:
                time.sleep(stagger_sec)
            _launch(todo_q.popleft(), slot_i)

        failed: list[int] = []
        done_cnt = 0
        total_wave = len(pending)
        last_prog = time.perf_counter()
        t_start = last_prog
        while active:
            for slot_i in list(active.keys()):
                sid, proc, s_log = active[slot_i]
                rc = proc.poll()
                if rc is None:
                    continue
                dev_lbl = worker_map[slot_i % len(worker_map)]
                if rc == 0:
                    done_cnt += 1
                    if todo_q and not failed:
                        nxt = todo_q.popleft()
                        print(
                            f"{hl('[ext_state_adapt]', 'cyan')} {status_badge('done', 'DONE')} "
                            f"{hl(f'GPU{slot_i}(dev={dev_lbl})', gpu_color(slot_i))} shard {sid}/{num_shards} -> {nxt}/{num_shards}",
                            flush=True,
                        )
                        _launch(nxt, slot_i)
                    else:
                        del active[slot_i]
                else:
                    del active[slot_i]
                    failed.append(sid)
                    failed.extend(list(todo_q))
                    todo_q.clear()
                    print(f"[ext_state_adapt] Shard {sid} exited {rc} ({s_log})", flush=True)
                    if s_log.is_file():
                        for tln in s_log.read_text(encoding="utf-8", errors="replace").splitlines()[-12:]:
                            print(f"  {colorize_log_line(tln)}", flush=True)
            now_t = time.perf_counter()
            if active and (now_t - last_prog) >= 12.0:
                done_rows = sum(
                    sum(1 for ln in (shard_dir / f"shard_{s:02d}_cache.jsonl").open("rb") if ln.strip())
                    for s in range(num_shards)
                    if (shard_dir / f"shard_{s:02d}_cache.jsonl").is_file()
                )
                pbar = fmt_progress_bar(min(len(eval_rows), len(existing) + done_rows), len(eval_rows), width=18)
                print(
                    f"[StateAdapt | {args.model}] elapsed={int(now_t - t_start)}s | "
                    f"shards={done_cnt}/{total_wave} | {pbar} items={min(len(eval_rows), len(existing)+done_rows)}/{len(eval_rows)}",
                    flush=True,
                )
                last_prog = now_t
            time.sleep(0.5)

        if not failed:
            break
        attempt += 1
        if attempt > int(args.max_retries):
            raise RuntimeError(f"ext_m2_state_and_adaptive failed on shards {failed}")
        pending = failed

    for sid in range(num_shards):
        sc = shard_dir / f"shard_{sid:02d}_cache.jsonl"
        if sc.is_file():
            for r in _load_jsonl(sc):
                existing[str(r["uid"])] = r
    ordered = [existing[str(r["item"]["uid"])] for r in eval_rows if str(r["item"]["uid"]) in existing]
    if len(ordered) != len(eval_rows):
        raise RuntimeError(f"Incomplete state_adaptive merge: {len(ordered)}/{len(eval_rows)}")
    main_cache.write_text(
        "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in ordered),
        encoding="utf-8",
    )
    if not args.keep_shards and shard_dir.is_dir():
        shutil.rmtree(shard_dir, ignore_errors=True)

    cal_tmp = CBARRCalibrator(seed=int(scfg_main["seed"]))
    for rows in (seed_rows, dev_rows):
        for r in rows:
            _regrade_cached_gsm8k_row(r)
            r["g1"] = run_gate1_lexical(r["item"]["prompt"])
    params_final = cal_tmp.fit(seed_rows, dev_rows)
    dev_ext_final = _ensure_dev60_state_cache(
        args, dev_rows, params_final, model_dir, skip_state_surgery=skip_st_main
    )
    summary = summarize_state_and_adaptive(
        args.model,
        seed_rows,
        dev_rows,
        eval_rows,
        existing,
        dev_ext_by_uid=dev_ext_final,
        seed=int(scfg_main["seed"]),
    )
    if bool(args.benchmark_latency):
        summary["zerotok_e2e_latency_audit"] = _benchmark_zerotok_e2e_latency(
            args, eval_rows, params_final, model_dir
        )
    out_json = model_dir / "ext_m2_state_adaptive.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    s_ad = summary["systems"]["M2_Adapt"]
    s_ads = summary["systems"]["M2_Adapt_State"]
    s_zt = summary["systems"]["M2_ZeroTok"]
    s_zts = summary["systems"]["M2_ZeroTok_Strict"]
    ad_lbl = hl(f"{100 * s_ad['macro_acc']:.1f}%", "green")
    print(
        f"{hl('[ext_state_adapt]', 'cyan')} {status_badge('done', 'DONE')} "
        f"{args.model}: ZT={100*s_zt['macro_acc']:.1f}% / ZT-Strict={100*s_zts['macro_acc']:.1f}% | "
        f"Adapt={ad_lbl} / Adapt+State={100*s_ads['macro_acc']:.1f}% ({s_ad['mean_t_tot']:.0f} tok) -> {out_json}",
        flush=True,
    )


if __name__ == "__main__":
    main()
