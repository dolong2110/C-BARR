"""Unit & live CPU integration tests for Qwen 4 (Qwen4-35B-A3B / FP8, qwen4_exp) support in C-BARR."""
from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys
import tempfile
from typing import Any
import unittest
from unittest import mock

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.ext_deltanet_blend import (
    generate_end_to_end_zerotok,
    generate_with_blended_deltanet,
    is_hybrid_recurrent_model,
    restore_memory_states,
)
from scripts.ext_prefill_mlp import _pool_prefill_last_token_state, _resolve_decoder_layers
from scripts.gpu_pool import (
    _estimate_disk_weight_gb,
    _estimate_model_billions,
    compute_slots_from_free_mem,
    host_ram_per_worker_gb,
    model_vram_per_worker_gb,
)
from src.engine import (
    CBARRDualModeEngine,
    build_qwen4_ple_cpu_device_map,
    ensure_deltanet_device_safe_kernels,
    ensure_qwen35_device_safe_kernels,
    is_fp8_model,
    is_qwen4_model,
    resolve_model_input_device,
)


class _TinyQwen4Tokenizer:
    """Minimal deterministic tokenizer supporting Qwen4 enable_thinking + reasoning_effort kwargs."""

    def __init__(self, vocab_size: int = 256) -> None:
        self.vocab_size = vocab_size
        self.eos_token_id = 2
        self.pad_token_id = 0
        self.unk_token_id = 1
        self.last_template_kwargs: dict[str, object] = {}

    def apply_chat_template(
        self,
        msgs: list[dict[str, str]],
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        enable_thinking: bool = True,
        reasoning_effort: str | None = None,
    ) -> str:
        if reasoning_effort is not None and reasoning_effort not in ("off", "low", "high", "xhigh"):
            raise ValueError(f"Unexpected reasoning effort {reasoning_effort}")
        self.last_template_kwargs = {
            "enable_thinking": enable_thinking,
            "reasoning_effort": reasoning_effort,
        }
        parts = [f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in msgs]
        if add_generation_prompt:
            if enable_thinking:
                parts.append("<|im_start|>assistant\n<think>\n")
            else:
                parts.append("<|im_start|>assistant\n<think>\n\n</think>\n\n")
        return "".join(parts)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if not text:
            return [3]
        # Compact deterministic byte-hashed IDs strictly inside [3, vocab_size - 1]
        words = text.split() or [text]
        out: list[int] = []
        for w in words[:24]:
            out.append(3 + (sum(ord(c) for c in w) % (self.vocab_size - 4)))
        return out or [3]

    def __call__(self, text: str, return_tensors: str = "pt") -> Any:
        from transformers import BatchEncoding

        ids = torch.tensor([self.encode(text)], dtype=torch.long)
        return BatchEncoding({"input_ids": ids, "attention_mask": torch.ones_like(ids)})

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        clean = [int(i) for i in ids if not (skip_special_tokens and int(i) in (0, 1, 2))]
        return " ".join(f"tok{i}" for i in clean)

    def convert_tokens_to_ids(self, tok_str: str) -> int:
        if tok_str in ("<|im_end|>", "<|endoftext|>"):
            return self.eos_token_id
        return self.unk_token_id


def _build_tiny_qwen4_model():
    from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig
    from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpForCausalLM

    torch.manual_seed(42)
    cfg = Qwen4ExpTextConfig(
        vocab_size=256,
        eos_token_id=2,
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_conv_kernel_dim=4,
        num_experts=4,
        num_experts_per_tok=2,
        hc_count=2,
        hc_lowrank=16,
        ple_layer_ids=[2],
        ple_embed_dim=32,
        ple_conv_kernel_dim=4,
        ngram_size=3,
        heads_per_ngram=2,
        ngram_vocab_size_base=64,
        make_ngram_vocab_size_divisible_by=16,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=16,
        indexer_budget=16,
        indexer_compress_ratio=4,
        layer_types=[
            "linear_attention",
            "linear_attention",
            "linear_attention",
            "indexed_attention",
        ],
    )
    return Qwen4ExpForCausalLM(cfg).eval()


class TestQwen4Support(unittest.TestCase):
    def test_qwen4_and_fp8_identification_and_hybrid_detection(self) -> None:
        self.assertTrue(is_qwen4_model("Qwen/Qwen4-35B-A3B"))
        self.assertTrue(is_qwen4_model("Qwen/Qwen4-35B-A3B-FP8"))
        self.assertFalse(is_qwen4_model("Qwen/Qwen3.5-4B"))
        self.assertFalse(is_qwen4_model("Qwen/Qwen3-4B"))

        self.assertTrue(is_fp8_model("Qwen/Qwen4-35B-A3B-FP8"))
        self.assertFalse(is_fp8_model("Qwen/Qwen4-35B-A3B"))

        self.assertTrue(is_hybrid_recurrent_model("Qwen/Qwen4-35B-A3B"))
        self.assertTrue(is_hybrid_recurrent_model("Qwen/Qwen4-35B-A3B-FP8"))
        self.assertFalse(is_hybrid_recurrent_model("Qwen/Qwen3-4B"))

    def test_reasoning_effort_validation_and_template_kwargs(self) -> None:
        with self.assertRaises(ValueError):
            CBARRDualModeEngine("Qwen/Qwen4-35B-A3B-FP8", reasoning_effort="medium")

        eng = object.__new__(CBARRDualModeEngine)
        eng.model_id = "Qwen/Qwen4-35B-A3B-FP8"
        eng.is_smollm3 = False
        eng.is_nemotron = False
        eng.is_qwen4 = True
        eng.uses_system_think_toggle = False
        eng.freeze_smollm3_date = ""
        eng.stage2_bridge = "classic"
        eng.reasoning_effort = "low"
        eng.tok = _TinyQwen4Tokenizer()

        p_no = eng.build_prompt_prefix("Respond with no commas.", enable_thinking=False)
        self.assertIn("</think>", p_no)
        self.assertEqual(
            eng.tok.last_template_kwargs,
            {"enable_thinking": False, "reasoning_effort": "off"},
        )

        p_th = eng.build_prompt_prefix("Solve 17 * 23.", enable_thinking=True)
        self.assertTrue(p_th.rstrip().endswith("<think>"))
        self.assertEqual(
            eng.tok.last_template_kwargs,
            {"enable_thinking": True, "reasoning_effort": "low"},
        )

        bridge = eng._render_turn2_user_bridge("Follow no commas.")
        self.assertIsNotNone(bridge)
        self.assertIn("Follow no commas.", str(bridge))
        self.assertEqual(
            eng.tok.last_template_kwargs,
            {"enable_thinking": False, "reasoning_effort": "off"},
        )

    def test_qwen4_device_safe_kernels_and_ple_device_map(self) -> None:
        self.assertTrue(ensure_qwen35_device_safe_kernels())
        self.assertIs(ensure_deltanet_device_safe_kernels, ensure_qwen35_device_safe_kernels)

        import transformers.models.qwen4_exp.modeling_qwen4_exp as q4_mod

        for name in (
            "causal_conv1d_update",
            "causal_conv1d_fn",
            "torch_chunk_gated_delta_rule",
            "torch_recurrent_gated_delta_rule",
        ):
            fn = getattr(q4_mod, name)
            self.assertTrue(getattr(fn, "_cbarr_device_safe", False), f"{name} not wrapped device-safe")

        fake_cfg = mock.MagicMock()
        fake_cfg.get_text_config.return_value = mock.MagicMock(ple_layer_ids=[2], num_hidden_layers=40)
        with mock.patch("transformers.AutoConfig.from_pretrained", return_value=fake_cfg):
            with mock.patch("torch.cuda.is_available", return_value=True), mock.patch(
                "torch.cuda.device_count", return_value=1
            ):
                dmap_1 = build_qwen4_ple_cpu_device_map("Qwen/Qwen4-35B-A3B-FP8", target_device="cuda:0")
                self.assertEqual(dmap_1[""], "cuda:0")
                self.assertEqual(dmap_1["model.layers.1.ple.ple_embedding.ngram_embedding"], "cpu")

            with mock.patch("torch.cuda.is_available", return_value=True), mock.patch(
                "torch.cuda.device_count", return_value=2
            ):
                dmap_2 = build_qwen4_ple_cpu_device_map("Qwen/Qwen4-35B-A3B", target_device="cuda")
                self.assertEqual(dmap_2["model.layers.0"], "cuda:0")
                self.assertEqual(dmap_2["model.layers.39"], "cuda:1")
                self.assertEqual(dmap_2["model.layers.1.ple.ple_embedding.ngram_embedding"], "cpu")

        # Multimodal Qwen4MoeForConditionalGeneration config uses model.language_model.* and offloads model.visual
        vlm_cfg = mock.MagicMock(model_type="qwen4_moe", vision_config={"depth": 24})
        vlm_cfg.get_text_config.return_value = mock.MagicMock(ple_layer_ids=[2], num_hidden_layers=40)
        with mock.patch("transformers.AutoConfig.from_pretrained", return_value=vlm_cfg):
            with mock.patch("torch.cuda.is_available", return_value=True), mock.patch(
                "torch.cuda.device_count", return_value=2
            ):
                dmap_vlm = build_qwen4_ple_cpu_device_map("Qwen/Qwen4-35B-A3B-FP8", target_device="cuda")
                self.assertEqual(dmap_vlm["model.visual"], "cpu")
                self.assertEqual(dmap_vlm["model.language_model.layers.0"], "cuda:0")
                self.assertEqual(dmap_vlm["model.language_model.layers.39"], "cuda:1")
                self.assertEqual(
                    dmap_vlm["model.language_model.layers.1.ple.ple_embedding.ngram_embedding"], "cpu"
                )

        # Verify transformers 5.26 int get_device_type() patch (both 0-arg and int-arg calls)
        from src.engine import _patch_transformers_int_device_type
        import transformers.utils.import_utils as _iu

        _patch_transformers_int_device_type()
        if hasattr(_iu, "get_device_type"):
            self.assertIsInstance(_iu.get_device_type(), str)
            self.assertIn(_iu.get_device_type(0), ("cuda", "rocm", "cpu"))
            self.assertEqual(_iu.get_device_type("cpu"), "cpu")

    def test_live_tiny_qwen4_exp_engine_cache_surgery_and_prefill_pool(self) -> None:
        """Runs a real 4-layer Qwen4ExpForCausalLM (3 DeltaNet + 1 QSA + PLE + HC) on CPU end-to-end."""
        model = _build_tiny_qwen4_model()
        tok = _TinyQwen4Tokenizer(vocab_size=256)
        self.assertEqual(resolve_model_input_device(model), torch.device("cpu"))

        # 1. CBARRDualModeEngine forward, probe, and capped Stage-1 -> Stage-2 cache continuation
        eng = object.__new__(CBARRDualModeEngine)
        eng.model_id = "Qwen/Qwen4-35B-A3B-FP8"
        eng.is_smollm3 = False
        eng.is_nemotron = False
        eng.is_qwen4 = True
        eng.uses_system_think_toggle = False
        eng.freeze_smollm3_date = ""
        eng.stage2_bridge = "classic"
        eng.reasoning_effort = "high"
        eng.device = "cpu"
        eng.temperature = 0.0
        eng.top_p = 1.0
        eng.presence_penalty = 0.0
        eng.sampling_seed = 42
        eng.tok = tok
        eng.model = model
        eng.eos_ids = {2}

        r_b0 = eng.run_direct_non_thinking("Answer without commas.", max_new_tokens=4)
        self.assertGreaterEqual(r_b0["T_final"], 1)
        r_probe = eng.run_gate2_fast_probe("Compute 12 + 34.", probe_tokens=4)
        self.assertIn("H_first", r_probe)
        self.assertTrue(np.isfinite(r_probe["H_mean"]))
        r_m2 = eng.run_capped_think_and_anchor(
            "Answer without commas.",
            budget_b=4,
            anchor_clause="do not use commas",
            anchor_locus="post_stripped",
            max_ans_tokens=4,
        )
        self.assertGreaterEqual(r_m2["T_final"], 1)

        # 2. Offline counterfactual state surgery on live Qwen4 DynamicCache (recurrent-only & conv+PLE+QSA eviction)
        out_rec = generate_with_blended_deltanet(
            model,
            tok,
            {2},
            "Write a short answer with no commas.",
            "checking steps carefully",
            alpha=0.5,
            max_ans_tokens=4,
            blend_conv=False,
            evict_think_kv=False,
            model_id="Qwen/Qwen4-35B-A3B",
        )
        self.assertEqual(out_rec["n_blended_layers"], 3)
        self.assertEqual(out_rec["n_blended_conv"], 0)
        self.assertEqual(out_rec["n_evicted_kv"], 0)
        self.assertEqual(out_rec["n_evicted_indexer"], 0)
        self.assertGreaterEqual(out_rec["gen_tokens"], 1)

        out_full = generate_with_blended_deltanet(
            model,
            tok,
            {2},
            "Write a short answer with no commas.",
            "checking steps carefully and planning details",
            alpha=0.75,
            max_ans_tokens=4,
            blend_conv=True,
            evict_think_kv=True,
            model_id="Qwen/Qwen4-35B-A3B",
        )
        # 3 DeltaNet recurrent layers; 3 DeltaNet conv_states[0] + 1 PLE conv_states[1] = 4 float conv states
        # (integer PLE conv_states[2] is aligned cleanly, never float-blended); 1 QSA KV + 1 QSA indexer evicted!
        self.assertEqual(out_full["n_blended_layers"], 3)
        self.assertEqual(out_full["n_blended_conv"], 4)
        self.assertEqual(out_full["n_evicted_kv"], 1)
        self.assertEqual(out_full["n_evicted_indexer"], 1)
        self.assertGreaterEqual(out_full["gen_tokens"], 1)

        # 3. Direct restore_memory_states invariant: PLE conv_states[2] stays int64 and aligns on eviction
        from transformers import DynamicCache

        c_p = DynamicCache(config=model.config)
        c_t = DynamicCache(config=model.config)
        with torch.no_grad():
            model(input_ids=torch.tensor([[10, 11, 12, 13, 14]]), past_key_values=c_p, use_cache=True)
            model(input_ids=torch.tensor([[10, 11, 12, 13, 14, 20, 21, 22]]), past_key_values=c_t, use_cache=True)
        st = restore_memory_states(c_t, c_p, alpha=0.5, blend_conv=True, evict_think_kv=True)
        self.assertEqual(st["n_evicted_indexer"], 1)
        self.assertEqual(c_t.layers[1].conv_states[2].dtype, torch.int64)
        self.assertTrue(torch.equal(c_t.layers[1].conv_states[2], c_p.layers[1].conv_states[2]))
        self.assertEqual(c_t.layers[3].indexer_keys.shape, c_p.layers[3].indexer_keys.shape)
        self.assertEqual(c_t.position_ids.shape, c_p.position_ids.shape)

        # 4. Single-pass end-to-end M2-ZeroTok on live Qwen4 (with and without QSA KV eviction)
        for evict_flag in (False, True):
            zt = generate_end_to_end_zerotok(
                model,
                tok,
                {2},
                "Write a short answer with no commas.",
                budget_b=3,
                alpha=0.5,
                max_ans_tokens=4,
                blend_conv=True,
                evict_think_kv=evict_flag,
                model_id="Qwen/Qwen4-35B-A3B",
            )
            self.assertEqual(zt["n_blended_layers"], 3)
            self.assertEqual(zt["n_blended_conv"], 4)
            self.assertEqual(zt["n_evicted_kv"], 1 if evict_flag else 0)
            self.assertEqual(zt.get("n_evicted_indexer", 0), 1 if evict_flag else 0)
            self.assertGreaterEqual(zt["T_final"], 1)

        # 5. Prefill MLP layer resolution & hyper-connection stream pooling (hc_count * H -> H)
        layers = _resolve_decoder_layers(model)
        self.assertIsNotNone(layers)
        self.assertEqual(len(layers), 4)
        captured: dict[str, torch.Tensor] = {}

        def _hook(_mod, _inp, out):
            captured["h"] = out[0] if isinstance(out, tuple) else out

        handle = layers[1].register_forward_hook(_hook)
        try:
            with torch.no_grad():
                model(input_ids=torch.tensor([[5, 6, 7, 8]]), use_cache=False)
        finally:
            handle.remove()
        self.assertEqual(tuple(captured["h"].shape), (1, 4, 2 * 64))
        pooled = _pool_prefill_last_token_state(captured["h"], model.config)
        self.assertEqual(pooled.shape, (64,))
        expected = captured["h"][0, -1, :].float().view(2, 64).mean(dim=0).numpy()
        np.testing.assert_allclose(pooled, expected, rtol=1e-5, atol=1e-5)

    def test_qwen4_gpu_pool_sizing_ple_offload_and_composite_slots(self) -> None:
        # Regression: MoE active suffix '-A3B' must NOT override total '35B'
        self.assertEqual(_estimate_model_billions("Qwen/Qwen4-35B-A3B"), 35.0)
        self.assertEqual(_estimate_model_billions("Qwen/Qwen4-35B-A3B-FP8"), 35.0)
        self.assertGreater(_estimate_disk_weight_gb("Qwen/Qwen4-35B-A3B"), 110.0)
        self.assertGreater(_estimate_disk_weight_gb("Qwen/Qwen4-35B-A3B-FP8"), 60.0)

        with mock.patch.dict(os.environ, {"CBARR_OFFLOAD_PLE_CPU": "0"}):
            v_bf16 = model_vram_per_worker_gb("Qwen/Qwen4-35B-A3B", stage="matrix")
            v_fp8 = model_vram_per_worker_gb("Qwen/Qwen4-35B-A3B-FP8", stage="matrix")
            self.assertGreater(v_bf16, 120.0)
            self.assertGreater(v_fp8, 60.0)
            self.assertLess(v_fp8, 72.0)

            eight_l40 = [
                {"id": str(i), "free_gb": 44.4, "total_gb": 46.0, "util_pct": 0.0}
                for i in range(8)
            ]
            # Live-calibrated FP8 (56.7 GiB measured -> 64 GiB budget) packs 4x 2-GPU workers across all 8 L40s!
            self.assertEqual(
                compute_slots_from_free_mem(
                    eight_l40, "Qwen/Qwen4-35B-A3B-FP8", workers_per_gpu="max", cpu_count=64
                ),
                ["0,1", "2,3", "4,5", "6,7"],
            )
            # BF16 (~124-130 GiB) -> 2 composite 4-GPU workers across 8x48GB L40
            self.assertEqual(
                compute_slots_from_free_mem(
                    eight_l40, "Qwen/Qwen4-35B-A3B", workers_per_gpu="max", cpu_count=64
                ),
                ["0,1,2,3", "4,5,6,7"],
            )

            two_h100 = [
                {"id": "0", "free_gb": 78.0, "total_gb": 80.0, "util_pct": 0.0},
                {"id": "1", "free_gb": 78.0, "total_gb": 80.0, "util_pct": 0.0},
            ]
            # Full-VRAM FP8 (64-68 GiB) fits on EACH 80GB H100 independently; BF16 spans both
            self.assertEqual(
                compute_slots_from_free_mem(two_h100, "Qwen/Qwen4-35B-A3B-FP8", cpu_count=64),
                ["0", "1"],
            )
            self.assertEqual(
                compute_slots_from_free_mem(two_h100, "Qwen/Qwen4-35B-A3B", cpu_count=64),
                ["0,1"],
            )

            # Busy GPUs for a single-GPU model (9B on 48GB) must STILL return [] (never hijack busy cards)
            busy_l40 = [
                {"id": "0", "free_gb": 15.0, "total_gb": 48.0, "util_pct": 85.0},
                {"id": "1", "free_gb": 15.0, "total_gb": 48.0, "util_pct": 85.0},
            ]
            self.assertEqual(compute_slots_from_free_mem(busy_l40, "Qwen/Qwen3.5-9B"), [])

        with mock.patch.dict(os.environ, {"CBARR_OFFLOAD_PLE_CPU": "1"}):
            v_fp8_off = model_vram_per_worker_gb("Qwen/Qwen4-35B-A3B-FP8", stage="matrix")
            r_fp8_off = host_ram_per_worker_gb("Qwen/Qwen4-35B-A3B-FP8", stage="matrix")
            self.assertLess(v_fp8_off, 43.0)
            self.assertGreater(r_fp8_off, 30.0)
            # With PLE offloaded to host RAM (~36.4 GiB GPU), FP8 fits 1 worker on EACH 48GB L40 card (8 workers!)
            eight_l40 = [
                {"id": str(i), "free_gb": 44.4, "total_gb": 46.0, "util_pct": 0.0}
                for i in range(8)
            ]
            self.assertEqual(
                compute_slots_from_free_mem(
                    eight_l40,
                    "Qwen/Qwen4-35B-A3B-FP8",
                    workers_per_gpu="max",
                    cpu_count=64,
                    host_avail_gb=512.0,
                ),
                ["0", "1", "2", "3", "4", "5", "6", "7"],
            )

    def test_run_gpu_qwen4_sh_mock_end_to_end(self) -> None:
        """Executes scripts/run_gpu_qwen4.sh --mock across matrix, blend, m2ext, external, math500, mlp, analyze."""
        import hashlib

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            data_dir = tmp_p / "data"
            out_dir = tmp_p / "outputs"
            data_dir.mkdir(parents=True, exist_ok=True)
            manifest: dict[str, str] = {}
            for split_name, n_keep in (
                ("seed_60.jsonl", 12),
                ("dev_60.jsonl", 12),
                ("eval_450.jsonl", 24),
                ("ifeval_diag_491.jsonl", 6),
                ("ifeval_diag_341_strict.jsonl", 6),
            ):
                src_lines = (ROOT / "data" / split_name).read_text(encoding="utf-8").splitlines()
                # Stratified slice across available slices so every slice has >=1 item
                by_slice: dict[str, list[str]] = {}
                for ln in src_lines:
                    by_slice.setdefault(json.loads(ln)["slice"], []).append(ln)
                picked: list[str] = []
                idx = 0
                while len(picked) < n_keep:
                    added = False
                    for sl in sorted(by_slice):
                        if idx < len(by_slice[sl]) and len(picked) < n_keep:
                            picked.append(by_slice[sl][idx])
                            added = True
                    if not added:
                        break
                    idx += 1
                dst = data_dir / split_name
                dst.write_text("\n".join(picked) + "\n", encoding="utf-8")
                manifest[split_name] = hashlib.sha256(dst.read_bytes()).hexdigest()
            (data_dir / "manifest_sha256.json").write_text(
                json.dumps(manifest, indent=2), encoding="utf-8"
            )

            proc = subprocess.run(
                [
                    "bash",
                    str(ROOT / "scripts" / "run_gpu_qwen4.sh"),
                    "--mock",
                    "--out-dir",
                    str(out_dir),
                    "--data-dir",
                    str(data_dir),
                    "--stages",
                    "matrix,blend,m2ext,external,math500,mlp,analyze",
                ],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")

            mdir = out_dir / "Qwen__Qwen4-35B-A3B-FP8"
            for expected_file in (
                mdir / "matrix_summary_strict341.json",
                mdir / "ext_deltanet_blend.json",
                mdir / "ext_deltanet_blend_conv_kv.json",
                mdir / "ext_m2_state_adaptive.json",
                mdir / "ext_external_baselines.json",
                mdir / "ext_math500_eval.json",
                mdir / "prefill_mlp_summary.json",
                out_dir / "stats_summary.json",
            ):
                self.assertTrue(expected_file.is_file(), f"Missing output {expected_file}")
            stats = json.loads((out_dir / "stats_summary.json").read_text(encoding="utf-8"))
            self.assertIn("Qwen/Qwen4-35B-A3B-FP8", stats["models"])

    def test_run_all_a_to_z_full_orchestrates_base_and_qwen4(self) -> None:
        """Verifies unified scripts/run_all_a_to_z.sh chains Stage 1 (base) + Stage 5 (Qwen 4) in one command."""
        import hashlib

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            data_dir = tmp_p / "data"
            out_dir = tmp_p / "outputs"
            fig_dir = tmp_p / "figs"
            data_dir.mkdir(parents=True, exist_ok=True)
            manifest: dict[str, str] = {}
            for split_name, n_keep in (
                ("seed_60.jsonl", 12),
                ("dev_60.jsonl", 12),
                ("eval_450.jsonl", 18),
                ("ifeval_diag_491.jsonl", 6),
                ("ifeval_diag_341_strict.jsonl", 6),
            ):
                src_lines = (ROOT / "data" / split_name).read_text(encoding="utf-8").splitlines()
                by_slice: dict[str, list[str]] = {}
                for ln in src_lines:
                    by_slice.setdefault(json.loads(ln)["slice"], []).append(ln)
                picked: list[str] = []
                idx = 0
                while len(picked) < n_keep:
                    added = False
                    for sl in sorted(by_slice):
                        if idx < len(by_slice[sl]) and len(picked) < n_keep:
                            picked.append(by_slice[sl][idx])
                            added = True
                    if not added:
                        break
                    idx += 1
                dst = data_dir / split_name
                dst.write_text("\n".join(picked) + "\n", encoding="utf-8")
                manifest[split_name] = hashlib.sha256(dst.read_bytes()).hexdigest()
            (data_dir / "manifest_sha256.json").write_text(
                json.dumps(manifest, indent=2), encoding="utf-8"
            )

            proc = subprocess.run(
                [
                    "bash",
                    str(ROOT / "scripts" / "run_all_a_to_z.sh"),
                    "--full",
                    "--mock",
                    "--no-push",
                    "--no-setup",
                    "--skip-preflight",
                    "--strict-only",
                    "--no-spotlight",
                    "--no-reviewer",
                    "--no-v07",
                    "--models",
                    "Qwen/Qwen3.5-0.8B",
                    "--data-dir",
                    str(data_dir),
                    "--out-dir",
                    str(out_dir),
                    "--fig-dir",
                    str(fig_dir),
                ],
                cwd=str(ROOT),
                env={**os.environ, "PYTHON_BIN": sys.executable, "CBARR_COLOR": "0"},
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
            self.assertTrue((out_dir / "Qwen__Qwen3.5-0.8B" / "matrix_summary_strict341.json").is_file())
            self.assertTrue((out_dir / "Qwen__Qwen4-35B-A3B-FP8" / "matrix_summary_strict341.json").is_file())
            stats = json.loads((out_dir / "stats_summary.json").read_text(encoding="utf-8"))
            self.assertIn("Qwen/Qwen3.5-0.8B", stats["models"])
            self.assertIn("Qwen/Qwen4-35B-A3B-FP8", stats["models"])

    def test_qwen4_trust_remote_code_first_and_reasoning_effort_fallback(self) -> None:
        """v0.8.3: Qwen4 tries trust_remote_code=True first, falls back to reasoning_effort-only, and sets add_special_tokens=False."""
        from src.engine import load_hf_tokenizer_and_model

        tok_calls: list[dict[str, Any]] = []
        model_calls: list[dict[str, Any]] = []

        class _StrictQwen4Tok:
            def __init__(self) -> None:
                self.seen_add_special: list[bool | None] = []

            def apply_chat_template(
                self,
                msgs: list[dict[str, str]],
                tokenize: bool = False,
                add_generation_prompt: bool = True,
                **kw: Any,
            ) -> str:
                if "enable_thinking" in kw and "reasoning_effort" in kw:
                    raise ValueError("Cannot specify both enable_thinking and reasoning_effort")
                return f"effort={kw.get('reasoning_effort', 'default')}"

            def __call__(self, text: str, return_tensors: str = "pt", add_special_tokens: bool | None = None) -> Any:
                from transformers import BatchEncoding

                self.seen_add_special.append(add_special_tokens)
                ids = torch.tensor([[3, 4]], dtype=torch.long)
                return BatchEncoding({"input_ids": ids, "attention_mask": torch.ones_like(ids)})

        strict_tok = _StrictQwen4Tok()

        class _DummyModel(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.p = torch.nn.Parameter(torch.zeros(1))

        def _fake_tok_from_pretrained(mid: str, **kw: Any) -> Any:
            tok_calls.append(dict(kw))
            return strict_tok

        def _fake_model_from_pretrained(mid: str, **kw: Any) -> Any:
            model_calls.append(dict(kw))
            return _DummyModel()

        with (
            mock.patch("src.engine.AutoTokenizer.from_pretrained", side_effect=_fake_tok_from_pretrained),
            mock.patch("src.engine.AutoModelForCausalLM.from_pretrained", side_effect=_fake_model_from_pretrained),
            mock.patch("src.engine.ensure_qwen35_device_safe_kernels", return_value=True),
        ):
            tok, _mdl, in_dev = load_hf_tokenizer_and_model(
                "Qwen/Qwen4-35B-A3B-FP8", device="cpu", dtype=torch.float32
            )

        self.assertEqual(len(tok_calls), 1)
        self.assertTrue(tok_calls[0].get("trust_remote_code"))
        self.assertEqual(len(model_calls), 1)
        self.assertTrue(model_calls[0].get("trust_remote_code"))
        self.assertEqual(model_calls[0].get("dtype"), "auto")
        self.assertIs(model_calls[0].get("use_kernels"), False)

        eng = CBARRDualModeEngine.__new__(CBARRDualModeEngine)
        eng.model_id = "Qwen/Qwen4-35B-A3B-FP8"
        eng.is_qwen4 = True
        eng.reasoning_effort = None
        eng.tok = tok
        rendered_off = eng._apply_chat_template_compat([{"role": "user", "content": "hi"}], enable_thinking=False)
        self.assertEqual(rendered_off, "effort=off")
        _ = eng._tokenize_formatted_prompt(rendered_off, in_dev)
        self.assertEqual(strict_tok.seen_add_special, [False])

    def test_prewarm_hf_hub_kernels_for_fp8_and_offline_guard(self) -> None:
        """v0.8.8: prewarm_hf_hub_kernels caches finegrained-fp8 and never locks FP8 shards offline."""
        from scripts.gpu_pool import prewarm_hf_hub_kernels

        # Non-FP8 / non-Qwen4 models return True immediately without touching HF Hub kernels
        self.assertTrue(prewarm_hf_hub_kernels("Qwen/Qwen3.5-4B"))

        fake_mod = mock.MagicMock()
        with (
            mock.patch.dict(os.environ, {"HF_HUB_OFFLINE": "0"}),
            mock.patch(
                "transformers.integrations.finegrained_fp8.load_finegrained_fp8_kernel",
                return_value=fake_mod,
            ) as mock_fg8,
            mock.patch("transformers.integrations.hub_kernels.lazy_load_kernel", return_value=fake_mod),
        ):
            self.assertTrue(prewarm_hf_hub_kernels("Qwen/Qwen4-35B-A3B-FP8"))
            mock_fg8.assert_called_once()

        # If kernel loading fails, returns False cleanly (never crashes prewarm)
        with (
            mock.patch.dict(os.environ, {"HF_HUB_OFFLINE": "0"}),
            mock.patch(
                "transformers.integrations.finegrained_fp8.load_finegrained_fp8_kernel",
                side_effect=RuntimeError("hub down"),
            ),
            mock.patch(
                "transformers.integrations.hub_kernels.lazy_load_kernel",
                side_effect=RuntimeError("hub down"),
            ),
        ):
            self.assertFalse(prewarm_hf_hub_kernels("Qwen/Qwen4-35B-A3B-FP8"))

    def test_v090_qwen4_state_surgery_defaults_and_adaptive_sym_guard(self) -> None:
        """v0.9.0: Qwen4 M2-ZeroTok uses alpha=0.75 + Conv+KV and zero-leakage sym_512_g2_gated triggers on dev drop."""
        from scripts.ext_m2_state_and_adaptive import (
            _needs_gpu_work,
            _run_item_extensions,
            calibrate_regime_adaptive_policy,
        )
        from src.routers import CalibratedRouterParams

        # 1. Verify _needs_gpu_work respects --force-state-surgery on IFEval prompts
        ife_row = {
            "item": {"uid": "ife_1", "slice": "ifeval_precision", "prompt": "Write a poem with no commas."},
            "m2_b128": {"t_think": "ok", "a_final": "hi", "T_think": 4, "T_wasted": 0, "T_final": 4, "z": 1},
            "m2_b256": {"t_think": "ok", "a_final": "hi", "T_think": 4, "T_wasted": 0, "T_final": 4, "z": 1},
            "m2_b512": {"t_think": "ok", "a_final": "hi", "T_think": 4, "T_wasted": 0, "T_final": 4, "z": 1},
        }
        cached_ext = {
            "uid": "ife_1",
            "m2_b512": {"a_final": "hi", "z": 1},
            "state_zero_tok": {"a_final": "old", "z": 0},
        }
        self.assertFalse(
            _needs_gpu_work(ife_row, cached_ext, skip_state_surgery=False, upgrade_v07=True, is_hybrid=True)
        )
        self.assertTrue(
            _needs_gpu_work(
                ife_row,
                cached_ext,
                skip_state_surgery=False,
                upgrade_v07=True,
                is_hybrid=True,
                force_state_surgery=True,
            )
        )

        # 2. Verify Qwen4 _run_item_extensions invokes alpha=0.75, blend_conv=True, evict_think_kv=True
        seen_calls: list[dict[str, Any]] = []

        def _fake_blend(*_args: Any, **kwargs: Any) -> dict[str, Any]:
            seen_calls.append(dict(kwargs))
            return {"a_final": "clean no comma output", "gen_tokens": 5, "decode_latency_ms": 1.0}

        fake_eng = mock.MagicMock()
        fake_eng.tok = mock.MagicMock(eos_token_id=2)
        fake_eng.eos_ids = {2}
        fake_eng.model = mock.MagicMock(generation_config=None)
        dummy_params = CalibratedRouterParams(
            coef=[0.0] * 5,
            intercept=0.0,
            tau_prob=0.5,
            tau_h_high=0.85,
            m2_escalation_rate_dev=0.2,
        )
        with (
            mock.patch("scripts.ext_m2_state_and_adaptive._is_native_engine", return_value=True),
            mock.patch("scripts.ext_m2_state_and_adaptive.generate_with_blended_deltanet", side_effect=_fake_blend),
            mock.patch("scripts.ext_m2_state_and_adaptive._annotate_run", side_effect=lambda _it, r: {**r, "z": 1}),
        ):
            _run_item_extensions(
                fake_eng,
                ife_row,
                dummy_params,
                model_id="Qwen/Qwen4-35B-A3B-FP8",
                mock=False,
                upgrade_v07=True,
                force_state_surgery=True,
                existing_ext=cached_ext,
            )
        self.assertEqual(len(seen_calls), 1)
        self.assertAlmostEqual(seen_calls[0]["alpha"], 0.75)
        self.assertTrue(seen_calls[0]["blend_conv"])
        self.assertTrue(seen_calls[0]["evict_think_kv"])

        # 3. Verify zero-leakage sym_512_g2_gated triggers when dev_60 m2_b256 < b0 and b1b_sym_gain < 0
        sym_dev = [
            {
                "item": {"uid": f"gsm_{i}", "slice": "gsm8k_easy", "prompt": f"John has {10+i} apples and buys {5+i} more. How many total?"},
                "b0": {"z": 1, "T_total": 100},
                "b1b": {"z": 0, "T_total": 300, "think_exhausted": False},
                "m2_b64": {"z": 1, "T_total": 120},
                "m2_b128": {"z": 1, "T_total": 150},
                "m2_b256": {"z": 0 if i < 2 else 1, "T_total": 200},
            }
            for i in range(4)
        ]
        cfg = calibrate_regime_adaptive_policy(sym_dev, sym_dev, dummy_params, is_hybrid=True)
        self.assertTrue(cfg["sym_512_g2_gated"])
        self.assertTrue(cfg["is_concise_dense_regime"])


if __name__ == "__main__":
    unittest.main()
