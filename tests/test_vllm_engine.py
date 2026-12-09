"""Offline verification tests for CBARRVLLMEngine, concurrent runners, and vllm_server_pool.sh."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import io
import json
import math
import os
import pathlib
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.parse
import urllib.request
from typing import Any
from unittest.mock import patch

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import (
    ext_external_baselines,
    ext_ifbench_ood,
    ext_m2_state_and_adaptive,
    ext_math500_eval,
)
from scripts.run_matrix import (
    _build_engine,
    _is_native_engine,
    cache_split_primitives,
    run_section6_diagnostics,
)
from src.engine import run_gate1_lexical
from src.routers import CalibratedRouterParams
from src.vllm_engine import (
    CBARRVLLMEngine,
    compute_entropy_from_top_logprobs,
    default_vllm_concurrency,
    parse_vllm_urls,
    wait_for_vllm_pool,
)


class _StubTokenizer:
    """Minimal deterministic whitespace tokenizer supporting Qwen4 chat templates offline."""

    eos_token_id = 2
    unk_token_id = 0

    def __init__(self) -> None:
        self._vocab: dict[str, int] = {"<unk>": 0, "<eos>": 2, "<think>": 3, "</think>": 4}
        self._rev: dict[int, str] = {v: k for k, v in self._vocab.items()}
        self._next_id = 10

    def _tok_id(self, tok: str) -> int:
        if tok not in self._vocab:
            self._vocab[tok] = self._next_id
            self._rev[self._next_id] = tok
            self._next_id += 1
        return self._vocab[tok]

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        if not text:
            return []
        return [self._tok_id(t) for t in text.split()]

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        out: list[str] = []
        for i in ids:
            tok = self._rev.get(int(i), f"t{i}")
            if skip_special_tokens and tok == "<eos>":
                continue
            out.append(tok)
        return " ".join(out)

    def convert_tokens_to_ids(self, tok: str) -> int | None:
        return self._vocab.get(tok)

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        enable_thinking: bool = False,
        **kwargs: Any,
    ) -> str:
        del tokenize, kwargs
        parts = [f"<|{m['role']}|>\n{m['content']}<|end|>" for m in messages]
        if add_generation_prompt:
            prefix = (
                "<|assistant|>\n<think>\n"
                if enable_thinking
                else "<|assistant|>\n<think>\n\n</think>\n\n"
            )
            parts.append(prefix)
        return "\n".join(parts)


class _FakeHTTPResp:
    def __init__(self, body: bytes, status: int = 200) -> None:
        self._body = body
        self.status = status

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> _FakeHTTPResp:
        return self

    def __exit__(self, *args: Any) -> None:
        del args


class _MockReplicaState:
    def __init__(
        self,
        *,
        reject_extra_once: bool = False,
        fail_503_once: bool = False,
        reject_high_logprobs: bool = False,
    ) -> None:
        self.lock = threading.Lock()
        self.calls = 0
        self.reject_extra_once = reject_extra_once
        self.fail_503_once = fail_503_once
        self.reject_high_logprobs = reject_high_logprobs
        self.seen_payloads: list[dict[str, Any]] = []


class _MockVLLMPoolTransport:
    """Thread-safe in-process OpenAI/vLLM HTTP transport mocking N independent replica URLs."""

    def __init__(
        self,
        replicas: dict[str, _MockReplicaState],
        model_name: str = "Qwen/Qwen4-35B-A3B-FP8",
    ) -> None:
        self.replicas = {u.rstrip("/"): st for u, st in replicas.items()}
        self.model_name = model_name

    def __call__(self, req: urllib.request.Request, *, timeout: float) -> _FakeHTTPResp:
        del timeout
        parsed = urllib.parse.urlparse(req.full_url)
        base = f"{parsed.scheme}://{parsed.netloc}"
        if base not in self.replicas:
            raise urllib.error.HTTPError(req.full_url, 404, "Not Found", {}, io.BytesIO(b"unknown replica"))
        state = self.replicas[base]

        if parsed.path == "/health":
            return _FakeHTTPResp(b"ok", 200)
        if parsed.path == "/v1/models":
            return _FakeHTTPResp(json.dumps({"data": [{"id": self.model_name}]}).encode("utf-8"), 200)
        if parsed.path != "/v1/completions":
            raise urllib.error.HTTPError(req.full_url, 404, "Not Found", {}, io.BytesIO(b"not found"))

        payload = json.loads((req.data or b"{}").decode("utf-8"))
        with state.lock:
            state.calls += 1
            state.seen_payloads.append(payload)
            if state.fail_503_once:
                state.fail_503_once = False
                raise urllib.error.HTTPError(
                    req.full_url, 503, "Service Unavailable", {}, io.BytesIO(b"transient overload")
                )
            if state.reject_extra_once and "add_special_tokens" in payload:
                state.reject_extra_once = False
                raise urllib.error.HTTPError(
                    req.full_url, 400, "Bad Request", {}, io.BytesIO(b"unknown field add_special_tokens")
                )
            if state.reject_high_logprobs and int(payload.get("logprobs") or 0) > 5:
                raise urllib.error.HTTPError(
                    req.full_url, 400, "Bad Request", {}, io.BytesIO(b"logprobs cannot exceed max_logprobs=5")
                )

        prompt = str(payload.get("prompt", ""))
        max_toks = int(payload.get("max_tokens", 32))
        want_lp = payload.get("logprobs")

        if prompt.endswith("<think>\n") or ("<think>\n" in prompt and "</think>" not in prompt):
            if max_toks >= 200:
                text = "Step 1 compute 2 + 2 = 4. Step 2 verify result. </think>\n#### 4"
                finish = "stop"
            else:
                text = "Step 1 compute 2 + 2 = 4. Step 2 still thinking"
                finish = "length"
        elif "\\boxed" in prompt or "MATH" in prompt or "box" in prompt.lower():
            text = "\\boxed{4}"
            finish = "stop"
        else:
            text = "#### 4"
            finish = "stop"

        toks = text.split()
        choice: dict[str, Any] = {
            "index": 0,
            "text": text,
            "finish_reason": finish,
        }
        if want_lp:
            choice["logprobs"] = {
                "tokens": toks,
                "top_logprobs": [
                    {tok: math.log(0.70), "alt_a": math.log(0.20), "alt_b": math.log(0.10)}
                    for tok in toks
                ],
            }
        resp = {
            "id": "cmpl-mock",
            "choices": [choice],
            "usage": {"prompt_tokens": 12, "completion_tokens": len(toks)},
        }
        return _FakeHTTPResp(json.dumps(resp).encode("utf-8"), 200)


class TestVLLMEngineAndRunners(unittest.TestCase):
    def test_parse_urls_and_entropy_math(self) -> None:
        with patch.dict(os.environ, {"CBARR_VLLM_URLS": "http://127.0.0.1:8100, http://127.0.0.1:8101/"}):
            self.assertEqual(
                parse_vllm_urls(None),
                ["http://127.0.0.1:8100", "http://127.0.0.1:8101"],
            )
            # Explicit disable must NOT fall back to env
            self.assertEqual(parse_vllm_urls("", allow_env_fallback=False), [])
            self.assertEqual(parse_vllm_urls([], allow_env_fallback=False), [])
            self.assertEqual(parse_vllm_urls("none"), [])
            self.assertEqual(parse_vllm_urls("hf"), [])

        self.assertEqual(default_vllm_concurrency(["http://a", "http://b"], 0), 32)
        self.assertEqual(default_vllm_concurrency(["http://a"], 12), 12)

        # Exact Shannon entropy check on complete distribution [0.5, 0.5] -> ln(2)
        h_half = compute_entropy_from_top_logprobs({"a": math.log(0.5), "b": math.log(0.5)})
        self.assertAlmostEqual(h_half, math.log(2.0), places=5)
        h_sharp = compute_entropy_from_top_logprobs({"a": math.log(0.99), "b": math.log(0.01)})
        self.assertLess(h_sharp, h_half)
        self.assertEqual(compute_entropy_from_top_logprobs({}), 0.0)

    def test_two_replica_pool_round_robin_retry_and_concurrency(self) -> None:
        u1, u2 = "http://127.0.0.1:8190", "http://127.0.0.1:8191"
        s1 = _MockReplicaState(reject_extra_once=True, fail_503_once=True)
        s2 = _MockReplicaState(reject_high_logprobs=True)
        transport = _MockVLLMPoolTransport({u1: s1, u2: s2})

        with (
            patch("src.vllm_engine._urlopen_compat", side_effect=transport),
            patch("src.vllm_engine.AutoTokenizer.from_pretrained", return_value=_StubTokenizer()),
        ):
            ready = wait_for_vllm_pool([u1, u2], timeout_sec=5.0, poll_sec=0.05)
            self.assertEqual(ready, [u1, u2])

            eng = _build_engine(
                "Qwen/Qwen4-35B-A3B-FP8",
                device_arg="auto",
                use_mock=False,
                vllm_urls=f"{u1},{u2}",
            )
            self.assertIsInstance(eng, CBARRVLLMEngine)
            self.assertFalse(_is_native_engine(eng))
            self.assertTrue(eng.is_qwen4)

            # Direct non-thinking (triggers 503 failover + extra-field downgrade seamlessly)
            b0 = eng.run_direct_non_thinking("What is 2 + 2?", max_new_tokens=64)
            self.assertIn("4", b0["a_final"])

            # Gate-2 probe triggers logprobs=20 -> 5 downgrade cleanly & returns finite entropy
            g1 = run_gate1_lexical("What is 2 + 2?")
            probe = eng.run_gate2_fast_probe("What is 2 + 2?", g1=g1, probe_tokens=32)
            self.assertEqual(eng.top_logprobs, 5)
            self.assertGreater(probe["H_mean"], 0.0)
            self.assertTrue(math.isfinite(probe["H_mean"]))

            b1b_s1: dict[str, Any] = {}
            b1b = eng.run_capped_think_and_anchor(
                "What is 2 + 2?",
                budget_b=512,
                anchor_clause="",
                max_ans_tokens=64,
                allow_budget_force=False,
                out_s1_cache=b1b_s1,
            )
            self.assertIn("4", b1b["a_final"])
            self.assertIn("gen_ids", b1b_s1)

            # 16-thread concurrent hammer across both replicas
            def _worker(i: int) -> str:
                out = eng.run_direct_non_thinking(f"Problem {i}: compute 2 + 2", max_new_tokens=32)
                return str(out["a_final"])

            with ThreadPoolExecutor(max_workers=16) as pool:
                outs = list(pool.map(_worker, range(24)))
            self.assertEqual(len(outs), 24)
            self.assertTrue(all("4" in x for x in outs))
            self.assertGreater(s1.calls, 0)
            self.assertGreater(s2.calls, 0)

    def test_concurrent_matrix_and_extension_runners_end_to_end(self) -> None:
        u1, u2 = "http://127.0.0.1:8192", "http://127.0.0.1:8193"
        s1, s2 = _MockReplicaState(), _MockReplicaState()
        transport = _MockVLLMPoolTransport({u1: s1, u2: s2})

        items = [
            {
                "uid": f"gsm8k_test_{i}",
                "dataset": "gsm8k",
                "slice": "gsm8k_easy",
                "prompt": f"Solve problem {i}: what is 2 + 2?",
                "gold": "4",
            }
            for i in range(6)
        ]
        with (
            patch("src.vllm_engine._urlopen_compat", side_effect=transport),
            patch("src.vllm_engine.AutoTokenizer.from_pretrained", return_value=_StubTokenizer()),
            tempfile.TemporaryDirectory() as tmp,
        ):
            tmp_dir = pathlib.Path(tmp)
            model_dir = tmp_dir / "Qwen__Qwen4-35B-A3B-FP8"
            model_dir.mkdir(parents=True, exist_ok=True)
            eng = CBARRVLLMEngine("Qwen/Qwen4-35B-A3B-FP8", base_urls=[u1, u2])

            # 1. Matrix cache_split_primitives + Section 6 diagnostics with concurrency=4
            eval_cache = model_dir / "eval_450_cache.jsonl"
            rows = cache_split_primitives(
                eng,
                items,
                eval_cache,
                full_eval_modes=True,
                run_calib_tiers=True,
                include_b512=False,
                concurrency=4,
            )
            self.assertEqual([r["item"]["uid"] for r in rows], [it["uid"] for it in items])
            self.assertTrue(all(int(r["b0"]["z"]) == 1 for r in rows))
            self.assertTrue(all("m2_b256" in r for r in rows))

            diag_summary = run_section6_diagnostics(
                eng,
                items[:2],
                [{"rationale_gold": "Step 1 add numbers cleanly."}],
                model_dir,
                concurrency=4,
            )
            self.assertIn("causal_attribution", diag_summary)

            # 2. Verify ext_m2_state_and_adaptive vLLM fast pass (--skip-state-surgery) + HF guard
            m2_args = argparse.Namespace(
                model="Qwen/Qwen4-35B-A3B-FP8",
                out_dir=str(tmp_dir),
                device="cpu",
                dtype="float32",
                shard_id=0,
                num_shards=1,
                shard_cache_override="",
                gpu_ids="",
                wait_gpu_min=1,
                seed=42,
                mock=False,
                offline=True,
                skip_state_surgery=True,
                allow_sampled_state_surgery=False,
                upgrade_v07=False,
                force_state_surgery=False,
                benchmark_latency=False,
                latency_limit=0,
                vllm_urls=f"{u1},{u2}",
                concurrency=4,
            )
            # Need >= 2 classes for calibrator or reuse pre-cached seed/dev rows with synthetic labels
            seed_rows = [json.loads(json.dumps(r)) for r in rows[:4]]
            dev_rows = [json.loads(json.dumps(r)) for r in rows[:4]]
            seed_rows[0]["b0"]["z"] = 0
            seed_rows[0]["fast_done"]["z"] = 0
            seed_rows[0]["m2_b128"]["z"] = 1
            dev_rows[0]["b0"]["z"] = 0
            dev_rows[0]["fast_done"]["z"] = 0
            dev_rows[0]["m2_b128"]["z"] = 1
            ext_m2_state_and_adaptive._run_worker(m2_args, seed_rows, dev_rows, rows, model_dir)
            self.assertTrue((model_dir / "ext_m2_state_adaptive.json").is_file())
            self.assertTrue((model_dir / "ext_m2_state_adaptive_cache.jsonl").is_file())

            # 3. Verify ext_external_baselines concurrent vLLM execution
            ext_args = argparse.Namespace(
                model="Qwen/Qwen4-35B-A3B-FP8",
                out_dir=str(tmp_dir),
                device="cpu",
                dtype="float32",
                shard_id=0,
                num_shards=1,
                shard_cache_override="",
                seed=42,
                mock=False,
                offline=True,
                with_composition=False,
                vllm_urls=f"{u1},{u2}",
                concurrency=4,
            )
            ext_external_baselines._run_worker(ext_args, seed_rows, dev_rows, rows, model_dir)
            self.assertTrue((model_dir / "ext_external_baselines.json").is_file())

            # 4. Verify ext_math500_eval concurrent vLLM execution
            math_items = [
                {
                    "uid": f"math500_m{i}",
                    "dataset": "math500",
                    "level": (i % 5) + 1,
                    "subject": "Algebra",
                    "prompt": f"Compute 2 + 2. Put your final answer in \\boxed{{}}.",
                    "gold": "4",
                }
                for i in range(5)
            ]
            math_args = argparse.Namespace(
                model="Qwen/Qwen4-35B-A3B-FP8",
                out_dir=str(tmp_dir),
                device="cpu",
                dtype="float32",
                shard_id=0,
                num_shards=1,
                shard_cache_override="",
                mock=False,
                offline=True,
                vllm_urls=f"{u1},{u2}",
                concurrency=4,
            )
            ext_math500_eval._run_worker(math_args, math_items, model_dir)
            math_out = json.loads((model_dir / "ext_math500_eval.json").read_text(encoding="utf-8"))
            self.assertEqual(math_out["systems"]["B0"]["acc_pct"], 100.0)

            # 5. Verify ext_ifbench_ood concurrent vLLM execution
            ifb_items = [
                {
                    "uid": f"ifb_{i}",
                    "prompt": "Compute 2 + 2 without exclamation marks.",
                    "instruction_id_list": ["punctuation:no_exclamation"],
                    "kwargs": [{}],
                }
                for i in range(4)
            ]
            ifb_args = argparse.Namespace(
                model="Qwen/Qwen4-35B-A3B-FP8",
                out_dir=str(tmp_dir),
                dataset_path="",
                calib_json="",
                allow_default_params=True,
                device="cpu",
                dtype="float32",
                mock=False,
                local_files_only=True,
                resume=True,
                shard_id=0,
                num_shards=1,
                shard_cache_override="",
                vllm_urls=f"{u1},{u2}",
                concurrency=4,
            )
            with patch.object(ext_ifbench_ood, "_load_ifbench_registry", return_value=None):
                ext_ifbench_ood._run_worker(
                    ifb_args, ifb_items, model_dir, model_dir / "ext_ifbench_ood.json"
                )
            self.assertTrue((model_dir / "ext_ifbench_ood.json").is_file())

            # 6. Verify strict state-surgery guard: _build_engine(..., vllm_urls="") ignores CBARR_VLLM_URLS
            with (
                patch.dict(os.environ, {"CBARR_VLLM_URLS": f"{u1},{u2}"}),
                patch("scripts.run_matrix.CBARRDualModeEngine", return_value="NATIVE_HF_SENTINEL") as mock_hf,
            ):
                got = _build_engine(
                    "Qwen/Qwen4-35B-A3B-FP8",
                    device_arg="cpu",
                    use_mock=False,
                    dtype_arg="float32",
                    vllm_urls="",
                )
                self.assertEqual(got, "NATIVE_HF_SENTINEL")
                mock_hf.assert_called_once()

    def test_vllm_server_pool_plan_auto_tp(self) -> None:
        env = dict(os.environ)
        env["PYTHON_BIN"] = sys.executable
        for model_id, expected_tp, expected_groups in (
            ("Qwen/Qwen4-35B-A3B-FP8", 2, 4),
            ("Qwen/Qwen4-35B-A3B", 4, 2),
            ("Qwen/Qwen3.5-9B", 1, 8),
        ):
            out = subprocess.check_output(
                [
                    "bash",
                    str(ROOT / "scripts" / "vllm_server_pool.sh"),
                    "plan",
                    "--model",
                    model_id,
                    "--gpus",
                    "0,1,2,3,4,5,6,7",
                    "--tp",
                    "auto",
                ],
                text=True,
                env=env,
            )
            plan = json.loads(out.strip())
            self.assertEqual(plan["tp"], expected_tp, f"Unexpected TP for {model_id}: {plan}")
            self.assertEqual(len(plan["groups"]), expected_groups, f"Unexpected groups for {model_id}: {plan}")


if __name__ == "__main__":
    unittest.main()
