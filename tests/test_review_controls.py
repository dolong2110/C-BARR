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


if __name__ == "__main__":
    unittest.main()
