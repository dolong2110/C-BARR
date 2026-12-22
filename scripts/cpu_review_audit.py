#!/usr/bin/env python3
"""Deterministic CPU audit of all frozen C-BARR caches for external review verification.

Computes exact paired statistics, ablations, and stratified checks that require zero GPU
compute directly from frozen item-level JSONL caches under `outputs/`:
  1. Gate-1-only + M2 (Gate-2 OFF) ablation across all 8 backbones + seed_60 positive counts.
  2. Pooled 8-backbone M2 vs B0 and M2-Adapt vs B0 (break-even price, Holm-8), plus 5-anchor
     M2-Adapt vs s1 (B=250) paired McNemar.
  3. Zero-shot IFBench paired McNemar (M2 vs B0 and M2 vs B1b) per anchor and pooled across 5 anchors.
  4. Stratified E_hurt recovery (exhausted vs naturally-closed B1b traces) + paired McNemar
     (C-Post vs C-Close; Qwen4 Conv+KV alpha=0.75 vs C-Close and vs C-Post) + Nemotron strict341
     C-Raw + dense s1(250) vs M2 on eval_450 IFEval-150.
  5. Proposition 1 Part (i) empirical Split CRC evaluation on dev_60 -> eval_450 (n=420 and n=450)
     across alpha in {0.02, 0.05, 0.10} + n=420 vs n=30 (ifeval_conflict) degradation audit.
  6. Normalized MATH-500 summary (including unconditional s1_1024, Adapt-Math tier counts,
     pooled 6-model paired McNemar, and Holm-6).
  7. Complete 3-seed T=0.6 Table 11 statistics (mean +/- SD incl. OAA_250, U_0.05, loop/exh)
     for both Qwen3.5-4B and SmolLM3-3B.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import pathlib
import sys
from typing import Any

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.ext_ifbench_ood import resolve_calibration_params  # noqa: E402
from scripts.ext_m2_state_and_adaptive import (  # noqa: E402
    _is_hybrid_deltanet_model,
    calibrate_regime_adaptive_policy,
)
from scripts.run_matrix import _regrade_cached_gsm8k_row  # noqa: E402
from scripts.sync_results import model_slug  # noqa: E402
from scripts.versioning import get_version_provenance  # noqa: E402
from src.engine import run_gate1_lexical  # noqa: E402
from src.metrics import (  # noqa: E402
    SLICE_ORDER,
    compute_oaa_t,
    exact_and_midp_mcnemar,
    holm_bonferroni,
)
from src.routers import CalibratedRouterParams, score_gate2_probability  # noqa: E402


ALL_8_MODELS = [
    "Qwen/Qwen3.5-0.8B",
    "Qwen/Qwen3.5-2B",
    "Qwen/Qwen3.5-4B",
    "Qwen/Qwen3.5-9B",
    "Qwen/Qwen4-35B-A3B-FP8",
    "nvidia/NVIDIA-Nemotron-Nano-9B-v2",
    "Qwen/Qwen3-4B",
    "HuggingFaceTB/SmolLM3-3B",
]

ANCHOR_5_MODELS = [
    "Qwen/Qwen3.5-4B",
    "Qwen/Qwen4-35B-A3B-FP8",
    "nvidia/NVIDIA-Nemotron-Nano-9B-v2",
    "Qwen/Qwen3-4B",
    "HuggingFaceTB/SmolLM3-3B",
]

MATH500_6_MODELS = [
    "Qwen/Qwen3.5-4B",
    "Qwen/Qwen3.5-9B",
    "Qwen/Qwen4-35B-A3B-FP8",
    "nvidia/NVIDIA-Nemotron-Nano-9B-v2",
    "Qwen/Qwen3-4B",
    "HuggingFaceTB/SmolLM3-3B",
]


def _load_jsonl(path: pathlib.Path, *, regrade_gsm8k: bool = False) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                r = json.loads(line)
                if regrade_gsm8k:
                    _regrade_cached_gsm8k_row(r)
                rows.append(r)
    return rows


def _macro_acc(rows: list[dict[str, Any]], zs: list[int]) -> float:
    by_sl: dict[str, list[int]] = {}
    for r, z in zip(rows, zs):
        by_sl.setdefault(str(r["item"]["slice"]), []).append(int(z))
    vals = [float(np.mean(by_sl[s])) for s in SLICE_ORDER if s in by_sl]
    return float(np.mean(vals)) if vals else 0.0


def _merge_probe_and_slow(probe: dict[str, Any], slow: dict[str, Any]) -> dict[str, Any]:
    out = dict(slow)
    t_probe = int(probe.get("T_probe", 0))
    out["T_probe"] = t_probe
    out["T_total"] = int(slow.get("T_total", 0)) + t_probe
    out["T_delib"] = t_probe + int(slow.get("T_think", 0))
    return out


def _select_m2_record(
    row: dict[str, Any],
    params: CalibratedRouterParams,
    tau_override: float | None = None,
) -> tuple[dict[str, Any], str]:
    """Deterministic replay of core M2 routing matching src/routers.py."""
    item = row["item"]
    prompt = str(item["prompt"])
    g1 = run_gate1_lexical(prompt)
    is_mc = ("(A)" in prompt and "(B)" in prompt and g1.phi_sym == 0)

    if g1.phi_prec == 1 and g1.phi_plan == 0 and g1.phi_sym == 0:
        return row["b0"], "g1_prec_fast"

    if g1.phi_plan == 1:
        if is_mc:
            return row["m2_b64"], "g1_plan_b64"
        if g1.phi_prec == 1 or g1.phi_sym == 1:
            return row["m2_b256_direct"], "g1_plan_b250"
        return row["m2_b128"], "g1_plan_b128"

    probe = row["probe"]
    p_slow = score_gate2_probability(g1, probe, params)
    tau = float(params.tau_prob if tau_override is None else tau_override)
    if p_slow < tau:
        return row["fast_done"], "g2_fast"

    h_max = float(probe.get("H_max", 0.0) or 0.0)
    if not math.isfinite(h_max):
        h_max = 0.0
    i_in = int(probe.get("I_inertia", 0) or 0)
    if is_mc:
        slow = row["m2_b64"]
    elif h_max >= float(params.tau_h_high) or i_in == 1:
        slow = row["m2_b256"]
    else:
        slow = row["m2_b128"]
    return _merge_probe_and_slow(probe, slow), "g2_esc"


def _select_m2_adapt_record(
    row: dict[str, Any],
    ext: dict[str, Any],
    params: CalibratedRouterParams,
    policy: dict[str, Any],
) -> dict[str, Any]:
    """Exact item-level replay of M2_Adapt matching scripts/ext_m2_state_and_adaptive.py."""
    g1 = run_gate1_lexical(str(row["item"]["prompt"]))
    probe = row["probe"]
    p_slow = score_gate2_probability(g1, probe, params)
    h_mean = float(probe.get("H_mean", 0.0) or 0.0)
    h_max = float(probe.get("H_max", 0.0) or 0.0)
    i_in = int(probe.get("I_inertia", 0) or 0)
    m2_512 = ext.get("m2_b512") or row.get("m2_b512") or row["m2_b256"]

    is_concise = bool(policy["is_concise_dense_regime"])
    sym_gain = float(policy["b1b_sym_gain_cal"])
    sym_g2_gated = bool(policy.get("sym_512_g2_gated", False))
    best_plan_tier = str(policy.get("best_plan_tier", "m2_b128" if is_concise else "m2_b512"))
    use_prec = bool(policy["use_prec_bridge"])
    best_g2 = str(policy["best_g2_tier"])

    if g1.phi_prec == 1 and g1.phi_plan == 0 and g1.phi_sym == 0:
        return row["m2_b128"] if use_prec else row["b0"]
    if g1.phi_plan == 1:
        if best_plan_tier == "m2_b512":
            return m2_512
        if best_plan_tier == "m2_b256":
            return row["m2_b256_direct"]
        return row["m2_b128"]
    if g1.phi_sym == 1:
        esc_sym = (
            (p_slow >= float(params.tau_prob) or i_in == 1)
            if sym_g2_gated
            else (sym_gain > 0.02 or i_in == 1 or h_max >= 0.60)
        )
        return _merge_probe_and_slow(probe, m2_512) if esc_sym else row["fast_done"]
    if best_g2 != "b0" and (h_mean >= 0.25 or i_in == 1):
        return _merge_probe_and_slow(probe, row[best_g2])
    return row["fast_done"]


def _audit_gate1_only_and_pooled(out_dir: pathlib.Path) -> dict[str, Any]:
    per_model: dict[str, Any] = {}
    pooled_m2_vs_b0 = [0, 0]
    pooled_g1_vs_b0 = [0, 0]
    pooled_m2_vs_g1 = [0, 0]
    pooled_adapt_vs_b0 = [0, 0]
    adapt_pvals: list[float] = []
    adapt_models: list[str] = []

    for model_id in ALL_8_MODELS:
        mdir = out_dir / model_slug(model_id)
        eval_p = mdir / "eval_450_cache.jsonl"
        seed_p = mdir / "seed_60_cache.jsonl"
        dev_p = mdir / "dev_60_cache.jsonl"
        if not eval_p.is_file():
            continue
        eval_rows = _load_jsonl(eval_p, regrade_gsm8k=True)
        seed_rows = _load_jsonl(seed_p, regrade_gsm8k=True) if seed_p.is_file() else []
        dev_rows = _load_jsonl(dev_p, regrade_gsm8k=True) if dev_p.is_file() else []
        params, _ = resolve_calibration_params(model_id, out_dir, None, mock=False)

        seed_pos_total = 0
        seed_g2_total = 0
        seed_g2_pos = 0
        for r in seed_rows:
            z0 = int(r["b0"]["z"])
            z128 = int(r["m2_b128"]["z"])
            pos = int(z128 > z0)
            seed_pos_total += pos
            g1 = run_gate1_lexical(str(r["item"]["prompt"]))
            is_g2 = (g1.phi_plan == 0) and not (g1.phi_prec == 1 and g1.phi_sym == 0)
            if is_g2:
                seed_g2_total += 1
                seed_g2_pos += pos

        b0_z = [int(r["b0"]["z"]) for r in eval_rows]
        b0_tok = [float(r["b0"]["T_total"]) for r in eval_rows]
        m2_recs, m2_branches = zip(*(_select_m2_record(r, params, tau_override=None) for r in eval_rows))
        g1_recs, _ = zip(*(_select_m2_record(r, params, tau_override=float("inf")) for r in eval_rows))

        m2_z = [int(x["z"]) for x in m2_recs]
        m2_tok = [float(x["T_total"]) for x in m2_recs]
        g1_z = [int(x["z"]) for x in g1_recs]
        g1_tok = [float(x["T_total"]) for x in g1_recs]

        mc_m2_b0 = exact_and_midp_mcnemar(b0_z, m2_z)
        mc_g1_b0 = exact_and_midp_mcnemar(b0_z, g1_z)
        mc_m2_g1 = exact_and_midp_mcnemar(g1_z, m2_z)

        pooled_m2_vs_b0[0] += int(mc_m2_b0["method_wins"])
        pooled_m2_vs_b0[1] += int(mc_m2_b0["base_wins"])
        pooled_g1_vs_b0[0] += int(mc_g1_b0["method_wins"])
        pooled_g1_vs_b0[1] += int(mc_g1_b0["base_wins"])
        pooled_m2_vs_g1[0] += int(mc_m2_g1["method_wins"])
        pooled_m2_vs_g1[1] += int(mc_m2_g1["base_wins"])

        # M2-Adapt vs B0 + break-even price (read frozen summary + re-verify use_state flags)
        ad_json_p = mdir / "ext_m2_state_adaptive.json"
        adapt_entry: dict[str, Any] = {}
        if ad_json_p.is_file():
            ad_d = json.loads(ad_json_p.read_text(encoding="utf-8"))
            ad_sys = ad_d["systems"]["M2_Adapt"]
            comp_b0 = ad_d["comparisons"]["M2_Adapt_vs_B0"]
            mc_ad_b0 = comp_b0["mcnemar"] if "mcnemar" in comp_b0 else comp_b0
            pooled_adapt_vs_b0[0] += int(mc_ad_b0["method_wins"])
            pooled_adapt_vs_b0[1] += int(mc_ad_b0["base_wins"])
            adapt_models.append(model_id)
            adapt_pvals.append(float(mc_ad_b0["p_exact"]))
            d_micro_pp = 100.0 * (float(ad_sys["micro_acc"]) - float(np.mean(b0_z)))
            d_macro_pp = 100.0 * (float(ad_sys["macro_acc"]) - _macro_acc(eval_rows, b0_z))
            d_tok = float(ad_sys["mean_t_tot"]) - float(np.mean(b0_tok))
            breakeven_pp_per_250 = (250.0 * d_micro_pp / d_tok) if d_tok > 0 and d_micro_pp > 0 else None
            acfg = ad_d.get("adaptive_calibration") or {}
            adapt_entry = {
                "macro_pct": 100.0 * float(ad_sys["macro_acc"]),
                "micro_pct": 100.0 * float(ad_sys["micro_acc"]),
                "u_005_pct": 100.0 * float(ad_sys["u_005"]),
                "mean_t_tot": float(ad_sys["mean_t_tot"]),
                "tok_ratio_vs_b0": float(ad_sys["mean_t_tot"]) / max(1.0, float(np.mean(b0_tok))),
                "delta_macro_vs_b0_pp": d_macro_pp,
                "delta_micro_vs_b0_pp": d_micro_pp,
                "breakeven_pp_per_250tok": breakeven_pp_per_250,
                "mcnemar_vs_b0": mc_ad_b0,
                "use_state_flags": {
                    "plan": bool(acfg.get("use_state_plan", False)),
                    "conf": bool(acfg.get("use_state_conf", False)),
                    "prec": bool(acfg.get("use_state_prec", False)),
                },
            }

        per_model[model_id] = {
            "seed_60_pos_total": seed_pos_total,
            "seed_60_g2_eligible": seed_g2_total,
            "seed_60_g2_pos": seed_g2_pos,
            "tau_star": float(params.tau_prob),
            "g2_escalated_eval": int(sum(1 for b in m2_branches if b == "g2_esc")),
            "b0_macro_pct": 100.0 * _macro_acc(eval_rows, b0_z),
            "b0_mean_t_tot": float(np.mean(b0_tok)),
            "g1_only_m2_macro_pct": 100.0 * _macro_acc(eval_rows, g1_z),
            "g1_only_m2_micro_pct": 100.0 * float(np.mean(g1_z)),
            "g1_only_m2_mean_t_tot": float(np.mean(g1_tok)),
            "full_m2_macro_pct": 100.0 * _macro_acc(eval_rows, m2_z),
            "full_m2_micro_pct": 100.0 * float(np.mean(m2_z)),
            "full_m2_mean_t_tot": float(np.mean(m2_tok)),
            "mcnemar_full_m2_vs_b0": mc_m2_b0,
            "mcnemar_g1_only_vs_b0": mc_g1_b0,
            "mcnemar_gate2_incremental": mc_m2_g1,
            "m2_adapt": adapt_entry,
        }

    if adapt_pvals:
        holm8 = holm_bonferroni(adapt_pvals)
        for mid, hp in zip(adapt_models, holm8):
            per_model[mid]["m2_adapt"]["p_holm_8_vs_b0"] = float(hp)

    def _pooled_mc(w: int, l: int) -> dict[str, Any]:
        return exact_and_midp_mcnemar([0] * w + [1] * l, [1] * w + [0] * l)

    return {
        "per_model": per_model,
        "pooled_8model_m2_vs_b0": _pooled_mc(*pooled_m2_vs_b0),
        "pooled_8model_g1_only_vs_b0": _pooled_mc(*pooled_g1_vs_b0),
        "pooled_8model_gate2_incremental": _pooled_mc(*pooled_m2_vs_g1),
        "pooled_8model_adapt_vs_b0": _pooled_mc(*pooled_adapt_vs_b0),
    }


def _audit_adapt_vs_s1_and_dense_ifeval(out_dir: pathlib.Path) -> dict[str, Any]:
    per_model: dict[str, Any] = {}
    pooled_w, pooled_l = 0, 0
    dense_ifeval_proxy: dict[str, Any] = {}

    for model_id in ANCHOR_5_MODELS:
        mdir = out_dir / model_slug(model_id)
        eval_p = mdir / "eval_450_cache.jsonl"
        ext_b_p = mdir / "ext_external_baselines_cache.jsonl"
        ext_a_p = mdir / "ext_m2_state_adaptive_cache.jsonl"
        ad_json_p = mdir / "ext_m2_state_adaptive.json"
        if not (eval_p.is_file() and ext_b_p.is_file() and ext_a_p.is_file() and ad_json_p.is_file()):
            continue
        eval_rows = _load_jsonl(eval_p, regrade_gsm8k=True)
        ext_b = {str(x["uid"]): x for x in _load_jsonl(ext_b_p)}
        ext_a = {str(x["uid"]): x for x in _load_jsonl(ext_a_p)}
        ad_d = json.loads(ad_json_p.read_text(encoding="utf-8"))
        policy = ad_d["adaptive_calibration"]
        params, _ = resolve_calibration_params(model_id, out_dir, None, mock=False)
        # Ensure base_tau_prob matches the frozen adaptive calibration
        params = dataclasses.replace(
            params,
            tau_prob=float(policy.get("base_tau_prob", params.tau_prob)),
            tau_h_high=float(policy.get("base_tau_h_high", params.tau_h_high)),
        )

        s1_z: list[int] = []
        ad_z: list[int] = []
        ife_s1_z: list[int] = []
        ife_m2_z: list[int] = []

        for r in eval_rows:
            uid = str(r["item"]["uid"])
            sl = str(r["item"]["slice"])
            s1_rec = ext_b[uid]["s1_b250"]
            s1_z.append(int(s1_rec["z"]))
            m2_rec, _ = _select_m2_record(r, params)
            if sl.startswith("ifeval_"):
                ife_s1_z.append(int(s1_rec["z"]))
                ife_m2_z.append(int(m2_rec["z"]))
            ad_rec = _select_m2_adapt_record(r, ext_a[uid], params, policy)
            ad_z.append(int(ad_rec["z"]))

        mc = exact_and_midp_mcnemar(s1_z, ad_z)
        pooled_w += int(mc["method_wins"])
        pooled_l += int(mc["base_wins"])
        per_model[model_id] = {
            "s1_macro_pct": 100.0 * _macro_acc(eval_rows, s1_z),
            "adapt_macro_pct": 100.0 * _macro_acc(eval_rows, ad_z),
            "mcnemar_adapt_vs_s1": mc,
        }
        if model_id in ("Qwen/Qwen3-4B", "HuggingFaceTB/SmolLM3-3B"):
            dense_ifeval_proxy[model_id] = {
                "n_ifeval": len(ife_s1_z),
                "s1_b250_pct": 100.0 * float(np.mean(ife_s1_z)),
                "m2_pct": 100.0 * float(np.mean(ife_m2_z)),
                "mcnemar_m2_vs_s1": exact_and_midp_mcnemar(ife_s1_z, ife_m2_z),
            }

    pooled_mc = exact_and_midp_mcnemar([0] * pooled_w + [1] * pooled_l, [1] * pooled_w + [0] * pooled_l)
    return {
        "per_model": per_model,
        "pooled_5anchor_adapt_vs_s1": pooled_mc,
        "dense_eval450_ifeval150_s1_vs_m2": dense_ifeval_proxy,
    }


def _audit_ifbench_pooled(out_dir: pathlib.Path) -> dict[str, Any]:
    per_model: dict[str, Any] = {}
    b0_w, b0_l = 0, 0
    b1_w, b1_l = 0, 0
    for model_id in ANCHOR_5_MODELS:
        p = out_dir / model_slug(model_id) / "ext_ifbench_ood.json"
        if not p.is_file():
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        mc0 = d.get("mcnemar", {}).get("M2_vs_B0", {})
        mc1 = d.get("mcnemar", {}).get("M2_vs_B1b", {})
        b0_w += int(mc0.get("method_wins", 0))
        b0_l += int(mc0.get("base_wins", 0))
        b1_w += int(mc1.get("method_wins", 0))
        b1_l += int(mc1.get("base_wins", 0))
        per_model[model_id] = {
            "b0_pct": d["systems"]["B0"]["prompt_strict_pct"],
            "b1b_pct": d["systems"]["B1b"]["prompt_strict_pct"],
            "m2_pct": d["systems"]["M2"]["prompt_strict_pct"],
            "mcnemar_vs_b0": mc0,
            "mcnemar_vs_b1b": mc1,
        }
    return {
        "per_model": per_model,
        "pooled_5anchor_vs_b0": exact_and_midp_mcnemar([0] * b0_w + [1] * b0_l, [1] * b0_w + [0] * b0_l),
        "pooled_5anchor_vs_b1b": exact_and_midp_mcnemar([0] * b1_w + [1] * b1_l, [1] * b1_w + [0] * b1_l),
    }


def _audit_stratified_ehurt(out_dir: pathlib.Path) -> dict[str, Any]:
    out: dict[str, Any] = {}
    strict_uids: set[str] = set()
    strict_ds = ROOT / "data" / "diag_341_strict.jsonl"
    if strict_ds.is_file():
        strict_uids = {str(r["uid"]) for r in _load_jsonl(strict_ds)}

    for model_id in ANCHOR_5_MODELS:
        mdir = out_dir / model_slug(model_id)
        eh_p = mdir / "diag_ehurt_cache.jsonl"
        ctrl_p = mdir / "diag_controls_cache.jsonl"
        bl_p = mdir / "ext_deltanet_blend_cache.jsonl"
        if not (eh_p.is_file() and ctrl_p.is_file()):
            continue

        eh_rows = _load_jsonl(eh_p)
        eh_by_uid = {
            str(r["item"]["uid"]): r
            for r in eh_rows
            if int(r["b0"]["z"]) == 1 and int(r["b1b"]["z"]) == 0
        }
        ctrls: dict[str, dict[str, int]] = {}
        for c in _load_jsonl(ctrl_p):
            uid = str(c["uid"])
            mode = str(c["mode"])
            z = int((c.get("grade") or {}).get("prompt_strict", (c.get("grade") or {}).get("z", 0)))
            ctrls.setdefault(mode, {})[uid] = z

        pool_uids = sorted(ctrls.get("B2a_post_anchor", {}).keys())
        exh_uids = [u for u in pool_uids if u in eh_by_uid and bool(eh_by_uid[u]["b1b"].get("think_exhausted"))]
        nat_uids = [u for u in pool_uids if u in eh_by_uid and not bool(eh_by_uid[u]["b1b"].get("think_exhausted"))]

        blends: dict[tuple[float, bool, bool], dict[str, int]] = {}
        if bl_p.is_file():
            for b in _load_jsonl(bl_p):
                key = (
                    round(float(b["alpha"]), 2),
                    bool(b.get("blend_conv_state", False)),
                    bool(b.get("evict_think_kv", False)),
                )
                z = int((b.get("grade") or {}).get("prompt_strict", (b.get("grade") or {}).get("z", 0)))
                blends.setdefault(key, {})[str(b["uid"])] = z

        cclose = blends.get((0.0, False, False), {})
        cpost = ctrls.get("B2a_post_anchor", {})
        cpre = ctrls.get("B1_pre_anchor", {})
        cswap = ctrls.get("A2_math_swap", {})
        ccut = ctrls.get("B3_early_cut_no_anchor", {})
        craw = ctrls.get("B2b_post_raw", {})

        entry: dict[str, Any] = {
            "n_ehurt": len(pool_uids),
            "n_exhausted": len(exh_uids),
            "n_naturally_closed": len(nat_uids),
            "exhausted_share_pct": 100.0 * len(exh_uids) / max(1, len(pool_uids)),
        }

        if cclose:
            common = [u for u in pool_uids if u in cclose and u in cpost]
            entry["mcnemar_cpost_vs_cclose_all"] = exact_and_midp_mcnemar(
                [cclose[u] for u in common], [cpost[u] for u in common]
            )

        if model_id == "Qwen/Qwen4-35B-A3B-FP8" and cclose:
            ckv_0 = blends.get((0.0, True, True), {})
            bl_075 = blends.get((0.75, False, False), {})
            ckv_075 = blends.get((0.75, True, True), {})

            def _rate(m: dict[str, int], uids: list[str]) -> dict[str, Any]:
                k = sum(m.get(u, 0) for u in uids)
                return {"k": k, "n": len(uids), "pct": 100.0 * k / max(1, len(uids))}

            entry["qwen4_naturally_closed_n35"] = {
                "C_Close": _rate(cclose, nat_uids),
                "C_Pre": _rate(cpre, nat_uids),
                "C_Swap": _rate(cswap, nat_uids),
                "ConvKV_a000": _rate(ckv_0, nat_uids),
                "C_Post": _rate(cpost, nat_uids),
                "Blend_a075": _rate(bl_075, nat_uids),
                "C_Cut": _rate(ccut, nat_uids),
                "ConvKV_a075": _rate(ckv_075, nat_uids),
                "mcnemar_convkv075_vs_cclose": exact_and_midp_mcnemar(
                    [cclose[u] for u in nat_uids], [ckv_075[u] for u in nat_uids]
                ),
                "mcnemar_convkv075_vs_cpost": exact_and_midp_mcnemar(
                    [cpost[u] for u in nat_uids], [ckv_075[u] for u in nat_uids]
                ),
                "mcnemar_cpost_vs_cclose": exact_and_midp_mcnemar(
                    [cclose[u] for u in nat_uids], [cpost[u] for u in nat_uids]
                ),
            }
            entry["qwen4_all_n78_paired"] = {
                "mcnemar_convkv075_vs_cclose": exact_and_midp_mcnemar(
                    [cclose[u] for u in pool_uids], [ckv_075[u] for u in pool_uids]
                ),
                "mcnemar_convkv075_vs_cpost": exact_and_midp_mcnemar(
                    [cpost[u] for u in pool_uids], [ckv_075[u] for u in pool_uids]
                ),
            }

        if strict_uids and craw:
            s_uids = [u for u in pool_uids if u in strict_uids and u in craw]
            if s_uids:
                entry["strict341_subset"] = {
                    "n": len(s_uids),
                    "c_post_k": sum(cpost[u] for u in s_uids),
                    "c_post_pct": 100.0 * sum(cpost[u] for u in s_uids) / len(s_uids),
                    "c_raw_k": sum(craw[u] for u in s_uids),
                    "c_raw_pct": 100.0 * sum(craw[u] for u in s_uids) / len(s_uids),
                }

        out[model_id] = entry
    return out


def _audit_prop1_and_split_crc(out_dir: pathlib.Path) -> dict[str, Any]:
    grid = [round(0.15 + 0.025 * i, 4) for i in range(29)] + [float("inf")]
    alphas = [0.02, 0.05, 0.10]
    per_model: dict[str, Any] = {}
    all_pass = 0
    total_checks = 0

    for model_id in ALL_8_MODELS:
        mdir = out_dir / model_slug(model_id)
        dev_p = mdir / "dev_60_cache.jsonl"
        eval_p = mdir / "eval_450_cache.jsonl"
        if not (dev_p.is_file() and eval_p.is_file()):
            continue
        dev_rows = _load_jsonl(dev_p, regrade_gsm8k=True)
        eval_rows = _load_jsonl(eval_p, regrade_gsm8k=True)
        params, _ = resolve_calibration_params(model_id, out_dir, None, mock=False)

        eval_420 = [r for r in eval_rows if str(r["item"]["slice"]) != "ifeval_conflict"]
        eval_30 = [r for r in eval_rows if str(r["item"]["slice"]) == "ifeval_conflict"]

        def _deg_rates(rows: list[dict[str, Any]], tau_ov: float | None = None) -> dict[str, Any]:
            n = len(rows)
            d_b1b = 0
            d_b0 = 0
            d_g2_b0 = 0
            for r in rows:
                rec, br = _select_m2_record(r, params, tau_override=tau_ov)
                zm = int(rec["z"])
                z1 = int(r["b1b"]["z"])
                z0 = int(r["b0"]["z"])
                d_b1b += int(z1 > zm)
                d_b0 += int(z0 > zm)
                if br.startswith("g2_"):
                    d_g2_b0 += int(z0 > zm)
            return {
                "n": n,
                "deg_b1b_k": d_b1b,
                "deg_b1b_pct": 100.0 * d_b1b / max(1, n),
                "deg_b0_k": d_b0,
                "deg_b0_pct": 100.0 * d_b0 / max(1, n),
                "deg_g2_b0_k": d_g2_b0,
                "deg_g2_b0_pct": 100.0 * d_g2_b0 / max(1, n),
            }

        crc_results: dict[str, Any] = {}
        n_dev = len(dev_rows)
        for alpha in alphas:
            chosen_tau = float("inf")
            chosen_dev_k = 0
            for tau in grid:
                dev_deg = _deg_rates(dev_rows, tau_ov=tau)["deg_g2_b0_k"]
                if (dev_deg + 1.0) / (n_dev + 1.0) <= alpha + 1e-12:
                    chosen_tau = tau
                    chosen_dev_k = dev_deg
                    break
            ev420 = _deg_rates(eval_420, tau_ov=chosen_tau)
            ev450 = _deg_rates(eval_rows, tau_ov=chosen_tau)
            passed_420 = (ev420["deg_g2_b0_pct"] / 100.0) <= alpha + 1e-12
            all_pass += int(passed_420)
            total_checks += 1
            crc_results[f"alpha_{alpha:.2f}"] = {
                "alpha": alpha,
                "tau_crc": None if math.isinf(chosen_tau) else chosen_tau,
                "tau_crc_str": "inf" if math.isinf(chosen_tau) else f"{chosen_tau:.3f}",
                "dev_g2_deg_k": chosen_dev_k,
                "eval420_g2_deg_k": ev420["deg_g2_b0_k"],
                "eval420_g2_deg_pct": ev420["deg_g2_b0_pct"],
                "eval450_g2_deg_k": ev450["deg_g2_b0_k"],
                "eval450_g2_deg_pct": ev450["deg_g2_b0_pct"],
                "passes_alpha_on_420": passed_420,
            }

        per_model[model_id] = {
            "shipped_eval420": _deg_rates(eval_420),
            "shipped_conf30": _deg_rates(eval_30),
            "shipped_eval450": _deg_rates(eval_rows),
            "part_i_split_crc": crc_results,
        }

    return {
        "part_i_split_crc_pass_count": f"{all_pass}/{total_checks}",
        "per_model": per_model,
    }


def _audit_math500_normalized(out_dir: pathlib.Path) -> dict[str, Any]:
    per_model: dict[str, Any] = {}
    s1_b0_w, s1_b0_l = 0, 0
    ad_b0_w, ad_b0_l = 0, 0
    ad_s1_w, ad_s1_l = 0, 0
    s1_pvals: list[float] = []
    ad_pvals: list[float] = []
    models_seen: list[str] = []

    for model_id in MATH500_6_MODELS:
        p = out_dir / model_slug(model_id) / "ext_math500_eval.json"
        if not p.is_file():
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        mc_s1_b0 = d["mcnemar"]["s1_1024_vs_B0"]
        mc_ad_b0 = d["mcnemar"]["M2_Adapt_vs_B0"]
        mc_ad_s1 = d["mcnemar"]["M2_Adapt_vs_s1_1024"]
        s1_b0_w += int(mc_s1_b0["method_wins"])
        s1_b0_l += int(mc_s1_b0["base_wins"])
        ad_b0_w += int(mc_ad_b0["method_wins"])
        ad_b0_l += int(mc_ad_b0["base_wins"])
        ad_s1_w += int(mc_ad_s1["method_wins"])
        ad_s1_l += int(mc_ad_s1["base_wins"])
        s1_pvals.append(float(mc_s1_b0["p_exact"]))
        ad_pvals.append(float(mc_ad_b0["p_exact"]))
        models_seen.append(model_id)
        per_model[model_id] = {
            "tier_counts": d.get("adapt_tier_counts", {}),
            "raw_vs_norm_flips": d.get("raw_vs_norm_flips", {}),
            "natural_close_rate_pct": d.get("natural_close_rate_pct", {}),
            "systems": d["systems"],
            "mcnemar": d["mcnemar"],
        }

    if models_seen:
        for mid, hs1, had in zip(models_seen, holm_bonferroni(s1_pvals), holm_bonferroni(ad_pvals)):
            per_model[mid]["p_holm_6_s1_1024_vs_b0"] = float(hs1)
            per_model[mid]["p_holm_6_adapt_vs_b0"] = float(had)

    def _pmc(w: int, l: int) -> dict[str, Any]:
        return exact_and_midp_mcnemar([0] * w + [1] * l, [1] * w + [0] * l)

    return {
        "per_model": per_model,
        "pooled_6model_s1_1024_vs_b0": _pmc(s1_b0_w, s1_b0_l),
        "pooled_6model_adapt_vs_b0": _pmc(ad_b0_w, ad_b0_l),
        "pooled_6model_adapt_vs_s1_1024": _pmc(ad_s1_w, ad_s1_l),
    }


def _audit_sampled_table11(out_dir: pathlib.Path) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for model_id in ("Qwen/Qwen3.5-4B", "HuggingFaceTB/SmolLM3-3B"):
        slug = model_slug(model_id)
        per_sys: dict[str, list[dict[str, float]]] = {}
        for seed in (42, 43, 44):
            sdir = out_dir / f"{slug}__T0.6_tp0.95_pp1.5_s{seed}"
            ms_p = sdir / "matrix_summary.json"
            ad_p = sdir / "ext_m2_state_adaptive.json"
            if not ms_p.is_file():
                continue
            ms = json.loads(ms_p.read_text(encoding="utf-8"))
            all_sys = dict(ms.get("systems", {}))
            for k, v in (ms.get("auxiliary_systems") or {}).items():
                all_sys[k] = v
            if ad_p.is_file():
                ad = json.loads(ad_p.read_text(encoding="utf-8"))
                for k, v in (ad.get("systems") or {}).items():
                    all_sys[k] = v

                # Compute exact OAA_250 for M2_Adapt from cached eval rows
                eval_p = sdir / "eval_450_cache.jsonl"
                ext_a_p = sdir / "ext_m2_state_adaptive_cache.jsonl"
                if eval_p.is_file() and ext_a_p.is_file() and "M2_Adapt" in all_sys:
                    eval_rows = _load_jsonl(eval_p, regrade_gsm8k=True)
                    ext_a = {str(x["uid"]): x for x in _load_jsonl(ext_a_p)}
                    policy = ad["adaptive_calibration"]
                    params, _ = resolve_calibration_params(model_id, out_dir, sdir / "calibration_summary.json", mock=False)
                    params = dataclasses.replace(
                        params,
                        tau_prob=float(policy.get("base_tau_prob", params.tau_prob)),
                        tau_h_high=float(policy.get("base_tau_h_high", params.tau_h_high)),
                    )
                    z_ad, td_ad = [], []
                    for r in eval_rows:
                        rec = _select_m2_adapt_record(r, ext_a[str(r["item"]["uid"])], params, policy)
                        z_ad.append(int(rec["z"]))
                        td_ad.append(int(rec.get("T_probe", 0)) + int(rec.get("T_think", 0)))
                    all_sys["M2_Adapt"]["oaa_250"] = compute_oaa_t(z_ad, td_ad, threshold_t=250)

            for sk in ("B0", "B1b", "M1c", "M2", "M2_Prec", "M2_ZeroTok", "M2_Adapt"):
                if sk not in all_sys:
                    continue
                sd = all_sys[sk]
                row_metrics = {
                    "macro_pct": 100.0 * float(sd["macro_acc"]),
                    "micro_pct": 100.0 * float(sd["micro_acc"]),
                    "oaa_250_pct": 100.0 * float(sd.get("oaa_250", 0.0)),
                    "u_005_pct": 100.0 * float(sd["u_005"]),
                    "mean_t_tot": float(sd["mean_t_tot"]),
                    "loop_pct": 100.0 * float(sd.get("loop_rate", 0.0)),
                    "exh_pct": 100.0 * float(sd.get("exhaust_rate", 0.0)),
                }
                for sl in SLICE_ORDER:
                    sl_v = (sd.get("slice_acc") or {}).get(sl)
                    if sl_v is not None:
                        row_metrics[sl] = 100.0 * float(sl_v)
                per_sys.setdefault(sk, []).append(row_metrics)

        summary_m: dict[str, Any] = {}
        for sk, rows_s in per_sys.items():
            if not rows_s:
                continue
            keys = list(rows_s[0].keys())
            summary_m[sk] = {
                k: {
                    "mean": float(np.mean([r[k] for r in rows_s])),
                    "std": float(np.std([r[k] for r in rows_s], ddof=1)) if len(rows_s) > 1 else 0.0,
                }
                for k in keys
            }
        out[model_id] = summary_m
    return out


def run_cpu_audit(out_dir: pathlib.Path, out_json: pathlib.Path) -> dict[str, Any]:
    prov = get_version_provenance(ROOT)
    report = {
        "code_version": prov["code_version"],
        "git_rev": prov["git_rev"],
        "gate1_and_pooled": _audit_gate1_only_and_pooled(out_dir),
        "adapt_vs_s1_and_dense_ifeval": _audit_adapt_vs_s1_and_dense_ifeval(out_dir),
        "ifbench_pooled": _audit_ifbench_pooled(out_dir),
        "stratified_ehurt": _audit_stratified_ehurt(out_dir),
        "prop1_and_split_crc": _audit_prop1_and_split_crc(out_dir),
        "math500_normalized": _audit_math500_normalized(out_dir),
        "sampled_table11": _audit_sampled_table11(out_dir),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run deterministic CPU review audit over frozen C-BARR caches.")
    parser.add_argument("--out-dir", type=str, default="outputs")
    parser.add_argument("--out-json", type=str, default="outputs/cpu_review_audit.json")
    args = parser.parse_args()
    rep = run_cpu_audit(pathlib.Path(args.out_dir), pathlib.Path(args.out_json))
    print(f"[cpu_review_audit] Saved -> {args.out_json}")
    print("  Pooled M2 vs B0 (8m):", rep["gate1_and_pooled"]["pooled_8model_m2_vs_b0"])
    print("  Pooled G1+M2 vs B0 (8m):", rep["gate1_and_pooled"]["pooled_8model_g1_only_vs_b0"])
    print("  Pooled Gate-2 incr (8m):", rep["gate1_and_pooled"]["pooled_8model_gate2_incremental"])
    print("  Pooled Adapt vs B0 (8m):", rep["gate1_and_pooled"]["pooled_8model_adapt_vs_b0"])
    print("  Pooled Adapt vs s1 (5a):", rep["adapt_vs_s1_and_dense_ifeval"]["pooled_5anchor_adapt_vs_s1"])
    print("  Pooled IFBench vs B0 (5a):", rep["ifbench_pooled"]["pooled_5anchor_vs_b0"])
    print("  Part (i) Split CRC pass:", rep["prop1_and_split_crc"]["part_i_split_crc_pass_count"])
    print("  Pooled MATH-500 s1(1024) vs B0:", rep["math500_normalized"]["pooled_6model_s1_1024_vs_b0"])
    print("  Pooled MATH-500 Adapt vs s1(1024):", rep["math500_normalized"]["pooled_6model_adapt_vs_s1_1024"])


if __name__ == "__main__":
    main()
