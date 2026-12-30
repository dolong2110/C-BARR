#!/usr/bin/env python3
"""Offline unit tests for v0.9.22 external-review fixes and GPU control suite."""

from __future__ import annotations

import copy
import json
import pathlib
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.ext_math500_eval import grade_math500_answer, summarize_math500_rows
from scripts.ext_review_controls import (
    ALL_CONTROLS,
    official_sampling_profile,
)
from scripts.sync_results import model_slug
from src.routers import CalibratedRouterParams


class TestReviewControls(unittest.TestCase):
    def test_math500_normalized_latex_grader(self) -> None:
        # Escaped spacing, currency symbols, braced commas, and LHS variable assignments
        self.assertTrue(grade_math500_answer(r"Therefore \boxed{x = 4}.", "4"))
        self.assertTrue(grade_math500_answer(r"\boxed{10\,000}", "10000"))
        self.assertTrue(grade_math500_answer(r"\boxed{10{,}000}", "10000"))
        self.assertTrue(grade_math500_answer(r"\boxed{\$12.50}", "12.5"))
        self.assertTrue(grade_math500_answer(r"\boxed{3\!\;+\ 2}", "5"))
        self.assertFalse(grade_math500_answer(r"\boxed{x = 5}", "4"))

    def test_math500_summarize_non_mutating_and_fields(self) -> None:
        item = {
            "uid": "m500_0",
            "level": 3,
            "prompt": "Solve x+1=5.",
            "gold": "4",
        }
        row = {
            "item": item,
            "probe": {
                "h1": 0.9,
                "h_mean": 0.8,
                "h_max": 1.2,
                "i_inertia": 1,
                "T_probe": 16,
                "raw_text": "Let us solve",
            },
            "b0": {"a_final": r"\boxed{5}", "z": 0, "T_total": 40, "T_think": 0, "T_inj": 0},
            "fast_done": {"a_final": r"\boxed{5}", "z": 0, "T_total": 45, "T_think": 0, "T_inj": 0},
            "b1b": {
                "a_final": "",
                "z": 0,
                "T_total": 2048,
                "T_think": 2048,
                "T_inj": 0,
                "truncated": True,
                "think_exhausted": True,
            },
            "m2_b250": {"a_final": r"\boxed{5}", "z": 0, "T_total": 290, "T_think": 250, "T_inj": 10},
            "m2_b512": {"a_final": r"\boxed{x = 4}", "z": 0, "T_total": 550, "T_think": 512, "T_inj": 10},
            "m2_b1024": {"a_final": r"\boxed{x = 4}", "z": 0, "T_total": 620, "T_think": 580, "T_inj": 10},
        }
        snap = copy.deepcopy(row)
        params = CalibratedRouterParams(
            coef=[0.5, 0.5, 0.5, 0.5, 0.5],
            intercept=0.0,
            tau_prob=0.1,
            tau_h_high=0.5,
            m2_escalation_rate_dev=0.2,
        )
        summary = summarize_math500_rows([row], "Qwen/Qwen4-35B-A3B-FP8", params, "test")
        # Must never mutate input row dicts in place
        self.assertEqual(row, snap)
        self.assertIn("s1_1024", summary["systems"])
        self.assertIn("s1_512", summary["systems"])
        self.assertIn("M2_Adapt", summary["systems"])
        self.assertAlmostEqual(summary["systems"]["s1_1024"]["acc_pct"], 100.0)
        self.assertIn("adapt_tier_counts", summary)
        self.assertIn("raw_vs_norm_flips", summary)
        self.assertIn("natural_close_rate_pct", summary)
        self.assertIn("s1_1024_vs_B0", summary["mcnemar"])
        self.assertIn("M2_Adapt_vs_s1_1024", summary["mcnemar"])

    def test_official_sampling_profiles(self) -> None:
        q4 = official_sampling_profile("Qwen/Qwen4-35B-A3B-FP8")
        self.assertEqual(q4["temperature"], 1.0)
        self.assertEqual(q4["top_k"], 20)
        self.assertEqual(q4["presence_penalty"], 1.5)

        q3 = official_sampling_profile("Qwen/Qwen3-4B")
        self.assertEqual(q3["temperature"], 0.6)
        self.assertEqual(q3["top_k"], 20)
        self.assertEqual(q3["presence_penalty"], 0.0)

        smol = official_sampling_profile("HuggingFaceTB/SmolLM3-3B")
        self.assertEqual(smol["temperature"], 0.6)
        self.assertEqual(smol["top_k"], 0)

    def test_cpu_review_audit_json_invariants(self) -> None:
        audit_p = REPO_ROOT / "outputs" / "cpu_review_audit.json"
        self.assertTrue(audit_p.is_file(), f"Missing {audit_p}")
        data = json.loads(audit_p.read_text(encoding="utf-8"))
        self.assertEqual(len(data["gate1_and_pooled"]["per_model"]), 8)
        self.assertEqual(data["prop1_and_split_crc"]["part_i_split_crc_pass_count"], "24/24")
        self.assertEqual(len(data["ifbench_pooled"]["per_model"]), 5)
        self.assertEqual(len(data["math500_normalized"]["per_model"]), 6)
        q4_d = data["stratified_ehurt"]["Qwen/Qwen4-35B-A3B-FP8"]
        self.assertEqual(q4_d["n_naturally_closed"], 35)

    def test_ext_review_controls_mock_all_hybrid_and_dense(self) -> None:
        src_dir = REPO_ROOT / "outputs" / model_slug("Qwen/Qwen3.5-4B")
        self.assertTrue((src_dir / "eval_450_cache.jsonl").is_file())

        with tempfile.TemporaryDirectory() as tmp:
            tmp_out = pathlib.Path(tmp) / "outputs"
            for model_id in ("Qwen/Qwen3.5-4B", "Qwen/Qwen3-4B"):
                dst = tmp_out / model_slug(model_id)
                dst.mkdir(parents=True, exist_ok=True)
                # Copy stratified slices of real caches so all 5 controls execute non-empty work
                eval_src = (src_dir / "eval_450_cache.jsonl").read_text(encoding="utf-8").splitlines()
                eval_pick = eval_src[:6] + eval_src[75:81]  # gsm8k_easy + gsm8k_hard
                (dst / "eval_450_cache.jsonl").write_text("\n".join(eval_pick) + "\n", encoding="utf-8")
                dev_src = (src_dir / "dev_60_cache.jsonl").read_text(encoding="utf-8").splitlines()
                (dst / "dev_60_cache.jsonl").write_text("\n".join(dev_src[-12:]) + "\n", encoding="utf-8")
                for fname, max_lines in (
                    ("diag_ehurt_cache.jsonl", 15),
                    ("diag_controls_cache.jsonl", 15),
                    ("ext_math500_cache.jsonl", 10),
                ):
                    src_f = src_dir / fname
                    if src_f.is_file():
                        lines = src_f.read_text(encoding="utf-8").splitlines()[:max_lines]
                        (dst / fname).write_text("\n".join(lines) + "\n", encoding="utf-8")
                cal_f = src_dir / "calibration_summary.json"
                if cal_f.is_file():
                    (dst / "calibration_summary.json").write_text(
                        cal_f.read_text(encoding="utf-8"), encoding="utf-8"
                    )

                res = subprocess.run(
                    [
                        sys.executable,
                        str(REPO_ROOT / "scripts" / "ext_review_controls.py"),
                        "--control",
                        "all",
                        "--model",
                        model_id,
                        "--out-dir",
                        str(tmp_out),
                        "--shards",
                        "1",
                        "--seeds",
                        "42,43",
                        "--limit",
                        "10",
                        "--mock",
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(res.returncode, 0, f"stderr:\n{res.stderr}\nstdout:\n{res.stdout}")

                for summary_name in (
                    "ext_review_forced_close.json",
                    "ext_review_counterfactual.json",
                    "ext_review_surgery_retention.json",
                    "ext_review_strict341_alpha.json",
                    "ext_review_official_sampling.json",
                ):
                    sp = dst / summary_name
                    self.assertTrue(sp.is_file(), f"Missing {sp} for {model_id}")
                    payload = json.loads(sp.read_text(encoding="utf-8"))
                    self.assertEqual(payload["model"], model_id)

                # Verify CPU-only resummarize-only works cleanly
                res2 = subprocess.run(
                    [
                        sys.executable,
                        str(REPO_ROOT / "scripts" / "ext_review_controls.py"),
                        "--control",
                        "all",
                        "--model",
                        model_id,
                        "--out-dir",
                        str(tmp_out),
                        "--resummarize-only",
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(res2.returncode, 0, res2.stderr)

    def test_gpu_runner_shell_syntax_and_dry_run(self) -> None:
        runner = REPO_ROOT / "scripts" / "run_gpu_review_controls.sh"
        syn = subprocess.run(["bash", "-n", str(runner)], capture_output=True, text=True)
        self.assertEqual(syn.returncode, 0, syn.stderr)
        dry = subprocess.run(
            ["bash", str(runner), "--dry-run", "--stage", "1,2"],
            capture_output=True,
            text=True,
        )
        self.assertEqual(dry.returncode, 0, dry.stderr)
        self.assertIn("forced_close_b1b", dry.stdout)
        self.assertIn("counterfactual_controls", dry.stdout)

    def test_live_gpu_api_signatures_bind_cleanly(self) -> None:
        import inspect
        from scripts.gpu_pool import select_worker_gpu_slots
        from src.engine import CBARRDualModeEngine, run_gate1_lexical
        from src.routers import select_tiered_budget

        inspect.signature(select_worker_gpu_slots).bind(
            "HuggingFaceTB/SmolLM3-3B",
            candidate_ids=None,
            workers_per_gpu="auto",
            max_gpus=8,
            stage="ext_controls",
        )
        g1 = run_gate1_lexical("Solve 2+2.")
        inspect.signature(CBARRDualModeEngine.run_gate2_fast_probe).bind(
            None, "Solve 2+2.", g1=g1, probe_tokens=32
        )
        inspect.signature(CBARRDualModeEngine.complete_fast_probe).bind(
            None, {}, max_ans_tokens=1024
        )
        inspect.signature(select_tiered_budget).bind("Solve 2+2.", g1, {}, 0.5)

    def test_live_non_mock_paths_all_5_controls(self) -> None:
        """Exercises mock=False branches of all 5 _run_*_item functions with real items and a stub engine."""
        from unittest import mock as umock
        import scripts.ext_review_controls as rc
        import scripts.ext_deltanet_blend as dnb

        src_dir = REPO_ROOT / "outputs" / model_slug("Qwen/Qwen3.5-4B")
        eval_row = json.loads((src_dir / "eval_450_cache.jsonl").open().readline())
        diag_row = json.loads((src_dir / "diag_ehurt_cache.jsonl").open().readline())
        math_row = json.loads((src_dir / "ext_math500_cache.jsonl").open().readline())

        class _FakeTok:
            def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
                return [1, 2, 3, 4]

        class _FakeEngine:
            def __init__(self) -> None:
                self.tok = _FakeTok()
                self.model = object()
                self.sampling_seed = 42

            def build_prompt_prefix(self, user_prompt: str, enable_thinking: bool) -> str:
                return f"<p>{user_prompt}</p>"

            def _render_turn2_user_bridge(self, user_instruction: str) -> str:
                return f"\n<user>{user_instruction}</user>\n"

            def _decode_raw(self, prompt_str: str, max_new_tokens: int, log_entropies: bool = False) -> dict:
                return {"raw_text": "The answer is \\boxed{42}.", "total_gen_tokens": 12, "latency_ms": 5.0}

            def run_diagnostic_control(self, prompt: str, cached_t_think: str, filler: list[int], mode: str) -> str:
                return "Clean diagnostic response."

            def run_direct_non_thinking(self, prompt: str, max_new_tokens: int = 1024) -> dict:
                return {"a_final": "42", "T_total": 10, "T_final": 10, "latency_ms": 4.0}

            def run_capped_think_and_anchor(self, prompt: str, **kwargs) -> dict:
                out_cache = kwargs.get("out_s1_cache")
                if isinstance(out_cache, dict):
                    out_cache["raw_text"] = "thinking..."
                exhausted = not kwargs.get("allow_budget_force", True)
                return {
                    "t_think": "thinking...",
                    "a_final": "" if exhausted else "42",
                    "T_think": 32,
                    "T_inj": 4,
                    "T_final": 0 if exhausted else 10,
                    "T_total": 32 if exhausted else 46,
                    "calls": 1,
                    "truncated": True,
                    "think_exhausted": exhausted,
                    "latency_ms": 8.0,
                }

            def run_gate2_fast_probe(self, prompt: str, g1=None, probe_tokens: int = 32) -> dict:
                return {
                    "H_first": 0.5,
                    "H_1": 0.5,
                    "H_mean": 0.6,
                    "H_max": 0.9,
                    "I_inertia": 0,
                    "T_probe": 16,
                    "fast_answer": "42",
                    "hit_eos": False,
                    "latency_ms": 3.0,
                }

            def complete_fast_probe(self, probe_out: dict, max_ans_tokens: int = 1024) -> dict:
                return {"a_final": "42", "T_total": 24, "T_final": 24, "calls": 1, "latency_ms": 5.0}

        eng = _FakeEngine()
        fake_blend = lambda *a, **kw: {"a_final": "\\boxed{42}", "gen_tokens": 12, "total_latency_ms": 9.0}
        fake_zt = lambda *a, **kw: {"a_final": "Clean zerotok answer.", "latency_ms": 11.0}
        params = CalibratedRouterParams(
            coef=[0.1, 0.1, 0.1, 0.1, 0.1],
            intercept=0.0,
            tau_prob=0.5,
            tau_h_high=0.8,
            m2_escalation_rate_dev=0.2,
        )

        with umock.patch.object(dnb, "generate_with_blended_deltanet", side_effect=fake_blend), \
             umock.patch.object(dnb, "generate_end_to_end_zerotok", side_effect=fake_zt):
            # 1. forced_close_b1b (eval_450 & math500)
            for sp, it in (("eval_450", eval_row["item"]), ("math500", math_row["item"])):
                r1 = rc._run_forced_close_item(
                    {"key": f"{sp}::0", "split": sp, "item": it, "t_think": "t", "b1b_T_think": 100, "b1b_latency_ms": 1.0},
                    eng,
                    mock=False,
                )
                self.assertIn(r1["z"], (0, 1))

            # 2. counterfactual_controls (all sub-experiments)
            for sub in ("dense_c_close", "placebo_bridge", "collateral_c_post", "collateral_conv_kv_075", "qwen4_kv_no_conv_075"):
                r2 = rc._run_counterfactual_item(
                    {"key": f"{sub}::0", "sub_exp": sub, "item": diag_row["item"], "t_think": "t", "think_exhausted": False},
                    eng,
                    {0},
                    model_id="Qwen/Qwen4-35B-A3B-FP8",
                    mock=False,
                )
                self.assertIn(r2["z"], (0, 1))

            # 3. surgery_retention (gsm8k_hard & math500_l45)
            for src_n, it in (("gsm8k_hard", eval_row["item"]), ("math500_l45", math_row["item"])):
                r3 = rc._run_surgery_retention_item(
                    {"key": f"m::{src_n}", "mode": "conv_kv", "alpha": 0.75, "uid": "u", "source": src_n, "item": it, "t_think": "t", "thinking_helped": True},
                    eng,
                    {0},
                    model_id="Qwen/Qwen3.5-4B",
                    mock=False,
                )
                self.assertIn(r3["z"], (0, 1))

            # 4. strict341_alpha (both splits)
            for sp in ("strict341_ehurt", "dev60_ifeval"):
                r4 = rc._run_strict341_alpha_item(
                    {"key": f"{sp}::0", "split": sp, "alpha": 0.75, "item": diag_row["item"], "t_think": "t"},
                    eng,
                    {0},
                    model_id="Qwen/Qwen3.5-4B",
                    mock=False,
                )
                self.assertIn(r4["z"], (0, 1))

            # 5. official_sampling
            r5 = rc._run_official_sampling_item(
                {"key": "seed=42::0", "seed": 42, "item": eval_row["item"]},
                eng,
                params,
                mock=False,
            )
            for sk in ("b0", "b1b", "b1b_fc", "s1_250", "m2", "m2_adapt"):
                self.assertIn(r5[sk]["z"], (0, 1))

    def test_batched_fast_paths_all_5_controls(self) -> None:
        """Exercises every batched/shared-prefill fast-path runner added in v0.9.27."""
        import unittest.mock as umock
        import scripts.ext_deltanet_blend as dnb
        import scripts.ext_review_controls as rc

        src_dir = REPO_ROOT / "outputs" / model_slug("Qwen/Qwen3.5-4B")
        eval_rows = [json.loads(l) for l in (src_dir / "eval_450_cache.jsonl").read_text().splitlines()[:4] if l.strip()]
        math_row = json.loads((src_dir / "ext_math500_cache.jsonl").read_text().splitlines()[0])
        diag_row = json.loads((src_dir / "diag_ehurt_cache.jsonl").read_text().splitlines()[0])

        class _FakeTok:
            pad_token_id = 0

            def encode(self, s: str, add_special_tokens: bool = False) -> list[int]:
                return [1 + (i % 7) for i in range(max(1, len(s.split())))]

            def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
                return "thinking step </think>\nThe answer is \\boxed{42}." if len(ids) > 4 else "short answer"

        class _FakeBatchEngine:
            def __init__(self) -> None:
                self.tok = _FakeTok()
                self.model = object()
                self.sampling_seed = 42
                self.eos_ids = {2}
                self.batch_calls = 0

            def build_prompt_prefix(self, user_prompt: str, enable_thinking: bool) -> str:
                return f"<p th={int(enable_thinking)}>{user_prompt}</p>"

            def _render_turn2_user_bridge(self, user_instruction: str) -> str:
                return f"\n<user>{user_instruction}</user>\n"

            def _build_reanchor_for_engine(self, truncated: bool, anchor_clause: str, locus: str):
                return f"\n</think>\n[Reminder: {anchor_clause}]\n", ""

            def _prefix_inertia_flag(self, res: dict, clean_fast: str, concise_probe: bool, horizon_k: int) -> int:
                return 0

            def _slice_precomputed_s1(self, b1b_s1: dict, budget_b: int) -> dict:
                ids = list(b1b_s1["gen_ids"][:budget_b])
                return {
                    "raw_text": self.tok.decode(ids),
                    "gen_ids": ids,
                    "total_gen_tokens": len(ids),
                    "content_tokens": len(ids),
                    "hit_eos": bool(b1b_s1["hit_eos"] and len(b1b_s1["gen_ids"]) <= budget_b),
                    "step_entropies": [],
                    "latency_ms": 2.0,
                }

            def batch_decode_raw(
                self,
                prompt_strs: list[str],
                max_new_tokens: int,
                *,
                batch_size: int = 16,
                log_entropies: bool = False,
                seed_offset: int = 0,
            ) -> list[dict]:
                self.batch_calls += 1
                out = []
                for idx, _p in enumerate(prompt_strs):
                    if max_new_tokens == 2048 and idx % 2 == 0:
                        # Exhausted unclosed <think> trace
                        out.append(
                            {
                                "raw_text": "still reasoning without closing tag",
                                "gen_ids": [5] * 300,
                                "total_gen_tokens": 300,
                                "content_tokens": 300,
                                "hit_eos": False,
                                "step_entropies": [],
                                "latency_ms": 6.0,
                            }
                        )
                    elif max_new_tokens == 2048:
                        out.append(
                            {
                                "raw_text": "short think</think>\nThe answer is \\boxed{42}.",
                                "gen_ids": [5] * 12 + [2],
                                "total_gen_tokens": 13,
                                "content_tokens": 12,
                                "hit_eos": True,
                                "step_entropies": [],
                                "latency_ms": 4.0,
                            }
                        )
                    else:
                        out.append(
                            {
                                "raw_text": "The answer is \\boxed{42}.",
                                "gen_ids": [3, 4, 5, 2],
                                "total_gen_tokens": 4,
                                "content_tokens": 3,
                                "hit_eos": not log_entropies,
                                "step_entropies": [0.4, 0.8, 1.1] if log_entropies else [],
                                "latency_ms": 3.0,
                            }
                        )
                return out

        eng = _FakeBatchEngine()
        multi_calls: list[int] = []

        def _fake_multi(model, tok, eos_ids, prompt_str, t_think, configs, **kw):
            multi_calls.append(len(configs))
            return [
                {"a_final": "\\boxed{42}", "gen_tokens": 8, "total_latency_ms": 2.5}
                for _ in configs
            ]

        fake_zt = lambda *a, **kw: {"a_final": "Clean zerotok answer.", "latency_ms": 4.0}
        params = CalibratedRouterParams(
            coef=[0.1, 0.1, 0.1, 0.1, 0.1],
            intercept=0.0,
            tau_prob=0.5,
            tau_h_high=0.8,
            m2_escalation_rate_dev=0.2,
        )

        with tempfile.TemporaryDirectory() as tmp, \
             umock.patch.object(dnb, "generate_with_blended_deltanet_multi_alpha", side_effect=_fake_multi), \
             umock.patch.object(dnb, "generate_end_to_end_zerotok", side_effect=fake_zt):
            tmp_p = pathlib.Path(tmp)

            # 1. Batched forced_close_b1b
            fc_out = tmp_p / "fc.jsonl"
            rc._run_forced_close_batch(
                [
                    {"key": "eval_450::0", "split": "eval_450", "item": eval_rows[0]["item"], "t_think": "t", "b1b_T_think": 100, "b1b_latency_ms": 1.0},
                    {"key": "math500::0", "split": "math500", "item": math_row["item"], "t_think": "t", "b1b_T_think": 120, "b1b_latency_ms": 1.0},
                ],
                eng,
                batch_size=8,
                out_jsonl=fc_out,
                t0=0.0,
            )
            self.assertEqual(len(fc_out.read_text().splitlines()), 2)

            # 2. Batched counterfactual_controls (text + state surgery)
            cf_out = tmp_p / "cf.jsonl"
            rc._run_counterfactual_batch(
                [
                    {"key": f"{sub}::0", "sub_exp": sub, "item": diag_row["item"], "t_think": "t", "think_exhausted": False}
                    for sub in ("dense_c_close", "placebo_bridge", "collateral_c_post", "collateral_conv_kv_075", "qwen4_kv_no_conv_075")
                ],
                eng,
                {2},
                model_id="Qwen/Qwen4-35B-A3B-FP8",
                batch_size=8,
                out_jsonl=cf_out,
                t0=0.0,
            )
            self.assertEqual(len(cf_out.read_text().splitlines()), 5)

            # 3. Shared-prefill grouped surgery_retention (10 configs for 1 uid -> 1 multi_alpha call!)
            sr_out = tmp_p / "sr.jsonl"
            sr_tasks = [
                {
                    "key": f"{mode}::a={a:.2f}::u0",
                    "mode": mode,
                    "alpha": a,
                    "uid": "u0",
                    "source": "gsm8k_hard",
                    "item": eval_rows[0]["item"],
                    "t_think": "t",
                    "thinking_helped": True,
                }
                for mode in ("blend_only", "conv_kv")
                for a in (0.0, 0.25, 0.5, 0.75, 1.0)
            ]
            rc._run_surgery_retention_grouped(
                sr_tasks, eng, {2}, model_id="Qwen/Qwen3.5-4B", alpha_batch_size=5, out_jsonl=sr_out, t0=0.0
            )
            self.assertEqual(len(sr_out.read_text().splitlines()), 10)
            self.assertIn(10, multi_calls)

            # 4. Shared-prefill grouped strict341_alpha (5 alphas -> 1 multi_alpha call + dev60)
            s341_out = tmp_p / "s341.jsonl"
            s341_tasks = [
                {"key": f"strict341_ehurt::a={a:.2f}::u0", "split": "strict341_ehurt", "alpha": a, "item": diag_row["item"], "t_think": "t"}
                for a in (0.0, 0.25, 0.5, 0.75, 1.0)
            ] + [
                {"key": "dev60_ifeval::a=0.50::u0", "split": "dev60_ifeval", "alpha": 0.5, "item": diag_row["item"], "t_think": ""}
            ]
            rc._run_strict341_alpha_grouped(
                s341_tasks, eng, {2}, model_id="Qwen/Qwen3.5-4B", alpha_batch_size=5, out_jsonl=s341_out, t0=0.0
            )
            self.assertEqual(len(s341_out.read_text().splitlines()), 6)
            self.assertIn(5, multi_calls)

            # 5. Bulk-batched official_sampling across 4 eval items
            os_out = tmp_p / "os.jsonl"
            os_tasks = [
                {"key": f"seed=42::{r['item']['uid']}", "seed": 42, "item": r["item"]}
                for r in eval_rows
            ]
            rc._run_official_sampling_batched(
                os_tasks, eng, params, batch_size=4, out_jsonl=os_out, t0=0.0
            )
            os_rows = [json.loads(l) for l in os_out.read_text().splitlines() if l.strip()]
            self.assertEqual(len(os_rows), 4)
            for row in os_rows:
                for sk in ("b0", "b1b", "b1b_fc", "s1_250", "m2", "m2_adapt"):
                    self.assertIn(row[sk]["z"], (0, 1))
            self.assertGreaterEqual(eng.batch_calls, 5)


if __name__ == "__main__":
    unittest.main()
