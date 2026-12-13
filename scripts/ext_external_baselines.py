#!/usr/bin/env python3
"""Option B Extension: Direct Published Training-Free External Baselines on eval_450 (N=450).

Evaluates three training-free inference baselines head-to-head against C-BARR (M2 / M2-Adapt)
on the exact frozen `eval_450` suite without modifying any existing caches:
  1. S1_B250        : Vanilla s1-style budget forcing (Muennighoff et al., 2025) at B=250 with
                      P_TERM + </think> termination, NO Gate-1 precision bypass, NO post-</think> anchor.
  2. PromptRep_B0   : Non-thinking Prompt Repetition (`x || x`, Leviathan et al., 2025).
  3. PromptRep_B250 : Pre-<think> Prompt Repetition (`x || x`) + B=250 budgeted thinking (no post-anchor),
                      directly contrasting pre-<think> repetition against C-BARR's post-</think> turn bridge.

Writes ONLY `ext_external_baselines_cache.jsonl` and `ext_external_baselines.json`.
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

from scripts.analyze_and_plot import paired_metric_bootstrap_ci
from scripts.gpu_pool import (
    _estimate_model_billions,
    prewarm_hf_model_weights,
    select_worker_gpu_slots,
)
from scripts.run_matrix import (
    _annotate_run,
    _build_engine,
    _load_jsonl,
    _regrade_cached_gsm8k_row,
    _release_accelerator_cache,
)
from scripts.sync_results import model_slug
from scripts.versioning import get_version_provenance
from src.engine import run_gate1_lexical
from src.logfmt import colorize_log_line, fmt_progress_bar, gpu_color, hl, status_badge
from src.vllm_engine import default_vllm_concurrency, parse_vllm_urls
from src.metrics import (
    evaluate_system_table,
    exact_and_midp_mcnemar,
)
from src.routers import (
    CBARRCalibrator,
    resolve_all_variants_for_item,
)


def _ensure_unpacked_jsonl(model_dir: pathlib.Path, stem: str) -> pathlib.Path:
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
    n = len(items)
    lo = (shard_id * n) // num_shards
    hi = ((shard_id + 1) * n) // num_shards
    return items[lo:hi]


def _make_repeated_prompt(prompt: str) -> str:
    """Leviathan et al. (2025) verbatim prompt repetition (`<QUERY>\\n\\n<QUERY>`)."""
    p = prompt.strip()
    return f"{p}\n\n{p}"


def _run_external_item(engine: Any, row: dict[str, Any]) -> dict[str, Any]:
    """Computes S1_B250, PromptRep_B0, and PromptRep_B250 for a single frozen eval_450 row."""
    item = row["item"]
    prompt_str = str(item["prompt"])
    g1 = run_gate1_lexical(prompt_str)
    rep_prompt = _make_repeated_prompt(prompt_str)

    # 1. Vanilla s1-style budget forcing (B=250, no Gate-1 bypass, no post-</think> anchor).
    # When g1.anchor_clause is empty, cached m2_b256_direct is bit-for-bit identical (B=250, anchor="").
    if not g1.anchor_clause and isinstance(row.get("m2_b256_direct"), dict) and "a_final" in row["m2_b256_direct"]:
        s1_b250 = dict(row["m2_b256_direct"])
    else:
        raw_s1 = engine.run_capped_think_and_anchor(
            prompt_str,
            budget_b=250,
            anchor_clause="",
            max_ans_tokens=1024,
            anchor_locus="post_stripped",
        )
        s1_b250 = _annotate_run(item, raw_s1)

    # 2. Prompt Repetition Non-Thinking (x || x, B=0)
    raw_pr_b0 = engine.run_direct_non_thinking(rep_prompt, max_new_tokens=1024)
    pr_b0 = _annotate_run(item, raw_pr_b0)

    # 3. Pre-<think> Prompt Repetition + Budgeted Thinking (x || x, B=250, no post-anchor)
    raw_pr_b250 = engine.run_capped_think_and_anchor(
        rep_prompt,
        budget_b=250,
        anchor_clause="",
        max_ans_tokens=1024,
        anchor_locus="post_stripped",
    )
    pr_b250 = _annotate_run(item, raw_pr_b250)

    return {
        "uid": str(item["uid"]),
        "slice": str(item["slice"]),
        "s1_b250": s1_b250,
        "promptrep_b0": pr_b0,
        "promptrep_b250": pr_b250,
    }


def _run_promptrep_probe_item(
    engine: Any,
    row: dict[str, Any],
    split_name: str,
    cached_promptrep_b0: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Runs Gate-2 K<=32 probe + stateful cache continuation on repeated prompt `x || x`."""
    item = row["item"]
    prompt_str = str(item["prompt"])
    g1 = run_gate1_lexical(prompt_str)
    rep_prompt = _make_repeated_prompt(prompt_str)
    pr_probe = engine.run_gate2_fast_probe(rep_prompt, g1=g1, probe_tokens=32)
    # Under greedy T=0 with empty ans_prefix, cached promptrep_b0 is bit-for-bit identical to complete_fast_probe
    if (
        cached_promptrep_b0 is not None
        and "a_final" in cached_promptrep_b0
        and pr_probe.get("ans_prefix", "") == ""
        and float(getattr(engine, "temperature", 0.0)) == 0.0
    ):
        pr_probe.pop("_kv_state", None)
        pr_fast_ann = dict(cached_promptrep_b0)
    else:
        pr_fast = engine.complete_fast_probe(pr_probe, max_ans_tokens=1024)
        pr_fast_ann = _annotate_run(item, pr_fast)
    # Strip heavy KV cache handle & raw step_entropies before JSON serialization
    probe_clean = {k: v for k, v in pr_probe.items() if k not in ("step_entropies", "_kv_state")}
    return {
        "uid": str(item["uid"]),
        "split": str(split_name),
        "slice": str(item["slice"]),
        "promptrep_probe": probe_clean,
        "promptrep_fast_done": pr_fast_ann,
    }


def _comp_row_complete(cached: dict[str, Any] | None) -> bool:
    if not isinstance(cached, dict):
        return False
    return (
        isinstance(cached.get("promptrep_probe"), dict)
        and isinstance(cached.get("promptrep_fast_done"), dict)
        and "a_final" in cached["promptrep_fast_done"]
    )


def _row_complete(cached: dict[str, Any] | None) -> bool:
    if not isinstance(cached, dict):
        return False
    return all(
        isinstance(cached.get(k), dict) and "a_final" in cached[k]
        for k in ("s1_b250", "promptrep_b0", "promptrep_b250")
    )


def summarize_external_baselines(
    model_id: str,
    seed_rows: list[dict[str, Any]],
    dev_rows: list[dict[str, Any]],
    eval_rows: list[dict[str, Any]],
    ext_by_uid: dict[str, dict[str, Any]],
    *,
    comp_by_uid: dict[str, dict[str, Any]] | None = None,
    state_adapt_by_uid: dict[str, dict[str, Any]] | None = None,
    lam_utility: float = 0.05,
    norm_tokens: float = 250.0,
    seed: int = 42,
    reg_c: float = 1.0,
) -> dict[str, Any]:
    """Summarizes B0, B1b, M2, S1_B250, PromptRep_B0, PromptRep_B250, and optional C-BARR + PromptRep(B=0)."""
    for rows in (seed_rows, dev_rows, eval_rows):
        for r in rows:
            _regrade_cached_gsm8k_row(r)
            r["g1"] = run_gate1_lexical(r["item"]["prompt"])

    calibrator = CBARRCalibrator(
        lam_utility=lam_utility, norm_tokens=norm_tokens, seed=seed, reg_c=reg_c
    )
    params = calibrator.fit(seed_rows, dev_rows)

    items = [r["item"] for r in eval_rows]
    runs_by_sys: dict[str, list[dict[str, Any]]] = {
        k: [] for k in ("B0", "B1b", "M2", "S1_B250", "PromptRep_B0", "PromptRep_B250")
    }
    rng_b2b = np.random.default_rng(seed)
    for r in eval_rows:
        uid = str(r["item"]["uid"])
        ext = ext_by_uid[uid]
        tmp_ext = {
            "item": r["item"],
            "s1_b250": dict(ext["s1_b250"]),
            "promptrep_b0": dict(ext["promptrep_b0"]),
            "promptrep_b250": dict(ext["promptrep_b250"]),
        }
        _regrade_cached_gsm8k_row(tmp_ext)
        base_v = resolve_all_variants_for_item(r, params, rng_b2b, params.m2_escalation_rate_dev)
        runs_by_sys["B0"].append(base_v["B0"])
        runs_by_sys["B1b"].append(base_v["B1b"])
        runs_by_sys["M2"].append(base_v["M2"])
        runs_by_sys["S1_B250"].append(tmp_ext["s1_b250"])
        runs_by_sys["PromptRep_B0"].append(tmp_ext["promptrep_b0"])
        runs_by_sys["PromptRep_B250"].append(tmp_ext["promptrep_b250"])

    # Optional Upgrade D: Empirical C-BARR + PromptRep(B=0) composition (zero-leakage calibrated on seed_60/dev_60)
    comp_cal_meta: dict[str, Any] = {}
    has_comp = bool(
        comp_by_uid
        and all(_comp_row_complete(comp_by_uid.get(str(r["item"]["uid"]))) for r in seed_rows)
        and all(_comp_row_complete(comp_by_uid.get(str(r["item"]["uid"]))) for r in dev_rows)
        and all(_comp_row_complete(comp_by_uid.get(str(r["item"]["uid"]))) for r in eval_rows)
    )
    if has_comp and comp_by_uid is not None:
        from scripts.ext_m2_state_and_adaptive import calibrate_regime_adaptive_policy

        def _splice_pr_row(r: dict[str, Any]) -> dict[str, Any]:
            cr = comp_by_uid[str(r["item"]["uid"])]
            pr_fast = dict(cr["promptrep_fast_done"])
            # Preserve exact GSM8K regrade if needed
            tmp = {"item": r["item"], "b0": pr_fast}
            _regrade_cached_gsm8k_row(tmp)
            pr_fast = tmp["b0"]
            patched = dict(r)
            patched["b0"] = pr_fast
            patched["fast_done"] = pr_fast
            patched["probe"] = dict(cr["promptrep_probe"])
            return patched

        seed_pr = [_splice_pr_row(r) for r in seed_rows]
        dev_pr = [_splice_pr_row(r) for r in dev_rows]
        eval_pr = [_splice_pr_row(r) for r in eval_rows]

        cal_pr = CBARRCalibrator(
            lam_utility=lam_utility, norm_tokens=norm_tokens, seed=seed, reg_c=reg_c
        )
        params_pr = cal_pr.fit(seed_pr, dev_pr)
        adapt_cfg_pr = calibrate_regime_adaptive_policy(seed_pr, dev_pr, params_pr)
        comp_cal_meta = {
            "tau_prob": float(params_pr.tau_prob),
            "tau_h_high": float(params_pr.tau_h_high),
            "dev_escalation_rate": float(params_pr.m2_escalation_rate_dev),
            "adaptive_calibration": adapt_cfg_pr,
        }

        runs_by_sys["M2_PromptRep"] = []
        has_512 = bool(
            state_adapt_by_uid
            and all(
                isinstance((state_adapt_by_uid.get(str(r["item"]["uid"])) or {}).get("m2_b512"), dict)
                for r in eval_rows
            )
        )
        if has_512:
            runs_by_sys["M2_Adapt_PromptRep"] = []

        rng_pr = np.random.default_rng(seed)
        is_concise = bool(adapt_cfg_pr["is_concise_dense_regime"])
        sym_gain = float(adapt_cfg_pr["b1b_sym_gain_cal"])
        use_prec = bool(adapt_cfg_pr["use_prec_bridge"])
        best_g2 = str(adapt_cfg_pr["best_g2_tier"])

        for r_orig, r_pr in zip(eval_rows, eval_pr):
            v_pr = resolve_all_variants_for_item(r_pr, params_pr, rng_pr, params_pr.m2_escalation_rate_dev)
            runs_by_sys["M2_PromptRep"].append(v_pr["M2"])

            if has_512 and state_adapt_by_uid is not None:
                uid = str(r_orig["item"]["uid"])
                tmp_512 = {"item": r_orig["item"], "m2_b512": dict(state_adapt_by_uid[uid]["m2_b512"])}
                _regrade_cached_gsm8k_row(tmp_512)
                m2_512 = tmp_512["m2_b512"]
                g1 = r_pr["g1"]
                probe = r_pr["probe"]
                if g1.phi_prec == 1 and g1.phi_plan == 0 and g1.phi_sym == 0:
                    c_ad = r_pr["m2_b128"] if use_prec else r_pr["b0"]
                elif g1.phi_plan == 1:
                    c_ad = r_pr["m2_b128"] if is_concise else m2_512
                elif g1.phi_sym == 1:
                    h_max = float(probe.get("H_max") or 0.0) if np.isfinite(float(probe.get("H_max") or 0.0)) else 0.0
                    if sym_gain > 0.02 or int(probe.get("I_inertia") or 0) == 1 or h_max >= 0.60:
                        c_ad = dict(m2_512)
                        c_ad["T_probe"] = probe["T_probe"]
                        c_ad["T_total"] = int(probe["T_probe"]) + int(m2_512["T_total"])
                        c_ad["calls"] = 2
                    else:
                        c_ad = r_pr["fast_done"]
                else:
                    h_mean = float(probe.get("H_mean") or 0.0) if np.isfinite(float(probe.get("H_mean") or 0.0)) else 0.0
                    if best_g2 == "b0":
                        c_ad = r_pr["fast_done"]
                    elif h_mean >= 0.25 or int(probe.get("I_inertia") or 0) == 1:
                        c_ad = dict(r_pr[best_g2])
                        c_ad["T_probe"] = probe["T_probe"]
                        c_ad["T_total"] = int(probe["T_probe"]) + int(c_ad["T_total"])
                        c_ad["calls"] = 2
                    else:
                        c_ad = r_pr["fast_done"]
                runs_by_sys["M2_Adapt_PromptRep"].append(c_ad)

    systems_out: dict[str, Any] = {}
    for k, rlist in runs_by_sys.items():
        st_raw = evaluate_system_table(items, rlist, lam_utility=lam_utility, norm_tokens=norm_tokens)
        systems_out[k] = {sk: sv for sk, sv in st_raw.items() if sk not in ("z_vec", "u_vec")}

    z_map = {k: [int(x["z"]) for x in rlist] for k, rlist in runs_by_sys.items()}
    comparisons: dict[str, Any] = {}
    pairs_to_test: list[tuple[str, str]] = [
        ("M2", "S1_B250"),
        ("M2", "PromptRep_B0"),
        ("M2", "PromptRep_B250"),
    ]
    if "M2_PromptRep" in runs_by_sys:
        pairs_to_test.extend([
            ("M2_PromptRep", "PromptRep_B0"),
            ("M2_PromptRep", "S1_B250"),
            ("M2_PromptRep", "M2"),
            ("M2_PromptRep", "B1b"),
        ])
    if "M2_Adapt_PromptRep" in runs_by_sys:
        pairs_to_test.extend([
            ("M2_Adapt_PromptRep", "PromptRep_B0"),
            ("M2_Adapt_PromptRep", "S1_B250"),
            ("M2_Adapt_PromptRep", "B0"),
            ("M2_Adapt_PromptRep", "B1b"),
        ])
    for cand, base in pairs_to_test:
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
            "delta_oaa250_pp": 100.0 * (float(systems_out[cand]["oaa_250"]) - float(systems_out[base]["oaa_250"])),
            "tok_savings_vs_base_pct": 100.0
            * (1.0 - float(systems_out[cand]["mean_t_tot"]) / max(1.0, float(systems_out[base]["mean_t_tot"]))),
        }

    prov = get_version_provenance(ROOT)
    out_obj: dict[str, Any] = {
        "model": model_id,
        "code_version": prov["code_version"],
        "git_rev": prov["git_rev"],
        "n_eval": len(eval_rows),
        "systems": systems_out,
        "comparisons": comparisons,
    }
    if comp_cal_meta:
        out_obj["promptrep_composition_calibration"] = comp_cal_meta
    return out_obj


def _load_optional_state_adapt(model_dir: pathlib.Path) -> dict[str, dict[str, Any]] | None:
    try:
        p = _ensure_unpacked_jsonl(model_dir, "ext_m2_state_adaptive_cache")
        return {str(r["uid"]): r for r in _load_jsonl(p)}
    except FileNotFoundError:
        return None


def _run_worker(
    args: argparse.Namespace,
    seed_rows: list[dict[str, Any]],
    dev_rows: list[dict[str, Any]],
    eval_rows: list[dict[str, Any]],
    model_dir: pathlib.Path,
) -> None:
    main_cache = model_dir / "ext_external_baselines_cache.jsonl"
    cache_path = pathlib.Path(args.shard_cache_override) if args.shard_cache_override else main_cache
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    existing: dict[str, dict[str, Any]] = {}
    if main_cache.is_file():
        for r in _load_jsonl(main_cache):
            existing[str(r["uid"])] = r
    if cache_path.is_file() and cache_path != main_cache:
        for r in _load_jsonl(cache_path):
            existing[str(r["uid"])] = r

    comp_main = model_dir / "ext_promptrep_comp_cache.jsonl"
    comp_cache_path = (
        pathlib.Path(args.shard_cache_override).with_name(
            pathlib.Path(args.shard_cache_override).stem + "_comp.jsonl"
        )
        if args.shard_cache_override
        else comp_main
    )
    comp_existing: dict[str, dict[str, Any]] = {}
    if comp_main.is_file():
        for r in _load_jsonl(comp_main):
            comp_existing[str(r["uid"])] = r
    if comp_cache_path.is_file() and comp_cache_path != comp_main:
        for r in _load_jsonl(comp_cache_path):
            comp_existing[str(r["uid"])] = r

    my_rows = _contiguous_slice(eval_rows, int(args.shard_id), int(args.num_shards))
    todo = [r for r in my_rows if not _row_complete(existing.get(str(r["item"]["uid"])))]

    comp_all: list[tuple[str, dict[str, Any]]] = []
    if bool(args.with_composition):
        combined = (
            [("seed_60", r) for r in seed_rows]
            + [("dev_60", r) for r in dev_rows]
            + [("eval_450", r) for r in eval_rows]
        )
        n_c = len(combined)
        lo_c = (int(args.shard_id) * n_c) // int(args.num_shards)
        hi_c = ((int(args.shard_id) + 1) * n_c) // int(args.num_shards)
        comp_all = [
            (sp, r)
            for sp, r in combined[lo_c:hi_c]
            if not _comp_row_complete(comp_existing.get(str(r["item"]["uid"])))
        ]

    if todo or comp_all:
        t0 = time.perf_counter()
        raw_vllm = getattr(args, "vllm_urls", None)
        eff_vllm_urls = (
            []
            if bool(args.mock)
            else (
                parse_vllm_urls(None)
                if raw_vllm is None
                else parse_vllm_urls(raw_vllm, allow_env_fallback=False)
            )
        )
        eff_conc = (
            default_vllm_concurrency(eff_vllm_urls, int(getattr(args, "concurrency", 0) or 0))
            if eff_vllm_urls
            else 1
        )
        engine = _build_engine(
            args.model,
            args.device,
            use_mock=bool(args.mock),
            dtype_arg=args.dtype,
            local_files_only=bool(args.offline),
            vllm_urls=eff_vllm_urls,
        )
        try:
            if todo:
                with cache_path.open("a", encoding="utf-8") as f_out:
                    if eff_conc > 1:
                        with ThreadPoolExecutor(max_workers=min(eff_conc, len(todo))) as pool:
                            futs = [pool.submit(_run_external_item, engine, r) for r in todo]
                            for idx, fut in enumerate(as_completed(futs), start=1):
                                rec = fut.result()
                                f_out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                                f_out.flush()
                                existing[rec["uid"]] = rec
                                if idx == len(todo) or idx % 25 == 0:
                                    print(
                                        f"[ext_baselines] vLLM: {idx}/{len(todo)} ext items ({time.perf_counter()-t0:.1f}s)",
                                        flush=True,
                                    )
                    else:
                        for idx, r in enumerate(todo, start=1):
                            rec = _run_external_item(engine, r)
                            f_out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                            f_out.flush()
                            existing[rec["uid"]] = rec
                            if idx % 16 == 0:
                                _release_accelerator_cache(str(getattr(engine, "device", "cpu")))
                            if idx == len(todo) or idx % 25 == 0:
                                print(
                                    f"[ext_baselines] Shard {args.shard_id}: {idx}/{len(todo)} ext items ({time.perf_counter()-t0:.1f}s)",
                                    flush=True,
                                )
            if comp_all:
                with comp_cache_path.open("a", encoding="utf-8") as f_comp:
                    if eff_conc > 1:
                        tasks_c = [
                            (sp, r, (existing.get(str(r["item"]["uid"])) or {}).get("promptrep_b0"))
                            for sp, r in comp_all
                        ]
                        with ThreadPoolExecutor(max_workers=min(eff_conc, len(tasks_c))) as pool:
                            futs_c = [
                                pool.submit(_run_promptrep_probe_item, engine, r, sp, cached_promptrep_b0=cpr0)
                                for sp, r, cpr0 in tasks_c
                            ]
                            for idx, fut in enumerate(as_completed(futs_c), start=1):
                                crec = fut.result()
                                f_comp.write(json.dumps(crec, ensure_ascii=False) + "\n")
                                f_comp.flush()
                                comp_existing[crec["uid"]] = crec
                                if idx == len(tasks_c) or idx % 25 == 0:
                                    print(
                                        f"[ext_baselines] vLLM: {idx}/{len(tasks_c)} PromptRep-comp items ({time.perf_counter()-t0:.1f}s)",
                                        flush=True,
                                    )
                    else:
                        for idx, (sp, r) in enumerate(comp_all, start=1):
                            uid_c = str(r["item"]["uid"])
                            cached_pr0 = (existing.get(uid_c) or {}).get("promptrep_b0")
                            crec = _run_promptrep_probe_item(engine, r, sp, cached_promptrep_b0=cached_pr0)
                            f_comp.write(json.dumps(crec, ensure_ascii=False) + "\n")
                            f_comp.flush()
                            comp_existing[crec["uid"]] = crec
                            if idx % 16 == 0:
                                _release_accelerator_cache(str(getattr(engine, "device", "cpu")))
                            if idx == len(comp_all) or idx % 25 == 0:
                                print(
                                    f"[ext_baselines] Shard {args.shard_id}: {idx}/{len(comp_all)} PromptRep-comp items ({time.perf_counter()-t0:.1f}s)",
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
        if comp_existing:
            all_uids = [str(r["item"]["uid"]) for r in (seed_rows + dev_rows + eval_rows)]
            comp_ordered = [comp_existing[u] for u in all_uids if u in comp_existing]
            comp_main.write_text(
                "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in comp_ordered),
                encoding="utf-8",
            )
        summary = summarize_external_baselines(
            args.model,
            seed_rows,
            dev_rows,
            eval_rows,
            existing,
            comp_by_uid=comp_existing or None,
            state_adapt_by_uid=_load_optional_state_adapt(model_dir),
            seed=int(args.seed),
        )
        out_json = model_dir / "ext_external_baselines.json"
        out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        sy = summary["systems"]
        extra_msg = ""
        if "M2_PromptRep" in sy:
            extra_msg += f" | M2+PR0={100*sy['M2_PromptRep']['macro_acc']:.1f}%"
        if "M2_Adapt_PromptRep" in sy:
            extra_msg += f" | Adapt+PR0={100*sy['M2_Adapt_PromptRep']['macro_acc']:.1f}%"
        print(
            f"{hl('[ext_baselines]', 'cyan')} {status_badge('done', 'DONE')} {args.model}: "
            f"S1_B250={100*sy['S1_B250']['macro_acc']:.1f}% ({sy['S1_B250']['mean_t_tot']:.0f}t) | "
            f"PromptRep_B0={100*sy['PromptRep_B0']['macro_acc']:.1f}% ({sy['PromptRep_B0']['mean_t_tot']:.0f}t) | "
            f"PromptRep_B250={100*sy['PromptRep_B250']['macro_acc']:.1f}% ({sy['PromptRep_B250']['mean_t_tot']:.0f}t) | "
            f"M2={100*sy['M2']['macro_acc']:.1f}%{extra_msg} -> {out_json}",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Published training-free external baselines (s1 B=250 + Prompt Repetition) on eval_450."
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
    parser.add_argument(
        "--with-composition",
        action="store_true",
        help="Also run stateful Gate-2 probing on x||x to evaluate M2+PromptRep(B=0) and M2-Adapt+PromptRep(B=0).",
    )
    parser.add_argument("--vllm-urls", type=str, default=None)
    parser.add_argument("--concurrency", type=int, default=0)
    parser.add_argument("--keep-shards", action="store_true")
    args = parser.parse_args()

    slug_eff = args.model_slug.strip() or model_slug(args.model)
    model_dir = pathlib.Path(args.out_dir) / slug_eff
    seed_rows = _load_jsonl(_ensure_unpacked_jsonl(model_dir, "seed_60_cache"))
    dev_rows = _load_jsonl(_ensure_unpacked_jsonl(model_dir, "dev_60_cache"))
    eval_rows = _load_jsonl(_ensure_unpacked_jsonl(model_dir, "eval_450_cache"))
    if args.limit > 0:
        eval_rows = eval_rows[: int(args.limit)]

    if args.shard_cache_override or int(args.num_shards) > 1:
        _run_worker(args, seed_rows, dev_rows, eval_rows, model_dir)
        return

    main_cache = model_dir / "ext_external_baselines_cache.jsonl"
    existing: dict[str, dict[str, Any]] = {}
    if main_cache.is_file():
        for r in _load_jsonl(main_cache):
            existing[str(r["uid"])] = r

    comp_main = model_dir / "ext_promptrep_comp_cache.jsonl"
    comp_existing: dict[str, dict[str, Any]] = {}
    if comp_main.is_file():
        for r in _load_jsonl(comp_main):
            comp_existing[str(r["uid"])] = r

    remaining = [r for r in eval_rows if not _row_complete(existing.get(str(r["item"]["uid"])))]
    remaining_comp = (
        [
            r
            for r in (seed_rows + dev_rows + eval_rows)
            if not _comp_row_complete(comp_existing.get(str(r["item"]["uid"])))
        ]
        if bool(args.with_composition)
        else []
    )
    eff_vllm_main = (
        []
        if args.mock
        else (
            parse_vllm_urls(None)
            if args.vllm_urls is None
            else parse_vllm_urls(args.vllm_urls, allow_env_fallback=False)
        )
    )
    if (not remaining and not remaining_comp) or args.mock or str(args.shards).strip() == "1" or bool(eff_vllm_main):
        args.num_shards = 1
        args.shard_id = 0
        _run_worker(args, seed_rows, dev_rows, eval_rows, model_dir)
        return

    cands = [x.strip() for x in args.gpu_ids.split(",") if x.strip()] if args.gpu_ids else None
    worker_map = select_worker_gpu_slots(
        args.model,
        candidate_ids=cands,
        workers_per_gpu=args.workers_per_gpu,
        max_gpus=8,
        wait_timeout_sec=int(args.wait_gpu_min) * 60,
        stage="w7_blend",
    ) or (cands or ["0"])
    if str(args.shards).strip().lower() == "auto":
        n_slots = max(1, len(worker_map))
    else:
        n_slots = min(max(1, int(args.shards)), max(1, len(worker_map)))

    if n_slots <= 1:
        args.num_shards = 1
        args.shard_id = 0
        _run_worker(args, seed_rows, dev_rows, eval_rows, model_dir)
        return

    num_shards = min(len(eval_rows), n_slots * 2)
    prewarmed = prewarm_hf_model_weights(args.model, offline=bool(args.offline))
    shard_dir = model_dir / "shards" / "ext_baselines"
    shard_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"{hl('[ext_baselines]', 'cyan')} Multi-shard launch: {hl(f'{n_slots} GPU slots', 'green')} "
        f"({num_shards} micro-shards, {len(remaining)} items) across {worker_map[:n_slots]}",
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
                "--seed", str(args.seed),
                "--limit", str(args.limit),
                "--shard-cache-override", str(s_cache),
            ]
            if args.with_composition:
                cmd.append("--with-composition")
            if args.offline or prewarmed:
                cmd.append("--offline")
            env = dict(os.environ)
            env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
            if prewarmed:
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
                            f"{hl('[ext_baselines]', 'cyan')} {status_badge('done', 'DONE')} "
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
                    print(f"[ext_baselines] Shard {sid} exited {rc} ({s_log})", flush=True)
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
                    f"[ExtBaselines | {args.model}] elapsed={int(now_t - t_start)}s | "
                    f"shards={done_cnt}/{total_wave} | {pbar} items={min(len(eval_rows), len(existing)+done_rows)}/{len(eval_rows)}",
                    flush=True,
                )
                last_prog = now_t
            time.sleep(0.5)

        if not failed:
            break
        attempt += 1
        if attempt > int(args.max_retries):
            raise RuntimeError(f"ext_external_baselines failed on shards {failed}")
        pending = failed

    for sid in range(num_shards):
        sc = shard_dir / f"shard_{sid:02d}_cache.jsonl"
        if sc.is_file():
            for r in _load_jsonl(sc):
                existing[str(r["uid"])] = r
        sc_c = sc.with_name(sc.stem + "_comp.jsonl")
        if sc_c.is_file():
            for r in _load_jsonl(sc_c):
                comp_existing[str(r["uid"])] = r
    ordered = [existing[str(r["item"]["uid"])] for r in eval_rows if str(r["item"]["uid"]) in existing]
    if len(ordered) != len(eval_rows):
        raise RuntimeError(f"Incomplete ext_external_baselines merge: {len(ordered)}/{len(eval_rows)}")
    main_cache.write_text(
        "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in ordered),
        encoding="utf-8",
    )
    if comp_existing:
        all_uids = [str(r["item"]["uid"]) for r in (seed_rows + dev_rows + eval_rows)]
        comp_ordered = [comp_existing[u] for u in all_uids if u in comp_existing]
        comp_main.write_text(
            "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in comp_ordered),
            encoding="utf-8",
        )
    if not args.keep_shards and shard_dir.is_dir():
        shutil.rmtree(shard_dir, ignore_errors=True)

    summary = summarize_external_baselines(
        args.model,
        seed_rows,
        dev_rows,
        eval_rows,
        existing,
        comp_by_uid=comp_existing or None,
        state_adapt_by_uid=_load_optional_state_adapt(model_dir),
        seed=int(args.seed),
    )
    out_json = model_dir / "ext_external_baselines.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    sy = summary["systems"]
    extra_msg = ""
    if "M2_PromptRep" in sy:
        extra_msg += f" | M2+PR0={100*sy['M2_PromptRep']['macro_acc']:.1f}%"
    if "M2_Adapt_PromptRep" in sy:
        extra_msg += f" | Adapt+PR0={100*sy['M2_Adapt_PromptRep']['macro_acc']:.1f}%"
    print(
        f"{hl('[ext_baselines]', 'cyan')} {status_badge('done', 'DONE')} {args.model}: "
        f"S1_B250={100*sy['S1_B250']['macro_acc']:.1f}% ({sy['S1_B250']['mean_t_tot']:.0f}t) | "
        f"PromptRep_B0={100*sy['PromptRep_B0']['macro_acc']:.1f}% ({sy['PromptRep_B0']['mean_t_tot']:.0f}t) | "
        f"PromptRep_B250={100*sy['PromptRep_B250']['macro_acc']:.1f}% ({sy['PromptRep_B250']['mean_t_tot']:.0f}t) | "
        f"M2={100*sy['M2']['macro_acc']:.1f}%{extra_msg} -> {out_json}",
        flush=True,
    )


if __name__ == "__main__":
    main()
