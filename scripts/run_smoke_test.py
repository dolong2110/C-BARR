"""Phase 3 (W3): End-to-End 12-Example Pipeline Smoke Test and Verification Gate 3."""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re
import sys
from typing import Any
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.engine import CBARRDualModeEngine, P_TERM, _build_reanchor_block, run_gate1_lexical
from src.graders import grade_item, has_4gram_repetition_loop, has_cot_spillover
from src.logfmt import banner, hl
from src.metrics import SLICE_ORDER
from scripts.run_matrix import cache_split_primitives, resolve_device_and_dtype
from scripts.versioning import get_version_provenance


class MockTokenizer:
    """Deterministic tokenizer for offline/CPU smoke testing of CBARRDualModeEngine."""

    def __init__(self, is_smollm3: bool = False):
        self.is_smollm3 = is_smollm3
        self.eos_token_id = [248046, 248044] if not is_smollm3 else 128001
        self.pad_token_id = 0
        self.unk_token_id = 999999

    def convert_tokens_to_ids(self, tok_str: str) -> int:
        mapping = {
            "<|im_end|>": 248044,
            "<|endoftext|>": 248046,
            "<|end_of_text|>": 128001,
            "</s>": 2,
        }
        return mapping.get(tok_str, self.unk_token_id)

    def apply_chat_template(
        self,
        msgs: list[dict[str, str]],
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        enable_thinking: bool = False,
    ) -> str:
        parts = []
        if self.is_smollm3:
            parts.append("<|im_start|>system\nMetadata: Today Date: 10 November 2026\n")
            for m in msgs:
                parts.append(f"<{m['role']}>{m['content']}</{m['role']}>\n")
            parts.append("<|im_start|>assistant\n")
            if enable_thinking:
                parts.append("<think>\n")
        else:
            for m in msgs:
                parts.append(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n")
            parts.append("<|im_start|>assistant\n")
            if enable_thinking:
                parts.append("<think>\n")
        return "".join(parts)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [idx + 10 for idx, _ in enumerate(text.split())]

    def decode(self, token_ids: list[int], skip_special_tokens: bool = False) -> str:
        return " ".join(f"tok{t}" for t in token_ids)


class MockDualModeEngine(CBARRDualModeEngine):
    """Subclasses CBARRDualModeEngine to exercise exact pipeline logic without 16GB GPU weights."""

    def __init__(
        self,
        model_id: str,
        freeze_smollm3_date: str = "01 November 2026",
        temperature: float = 0.0,
        top_p: float = 1.0,
        presence_penalty: float = 0.0,
        sampling_seed: int = 42,
        stage2_bridge: str = "classic",
    ):
        self.model_id = model_id
        self.is_smollm3 = "smollm3" in model_id.lower()
        self.freeze_smollm3_date = freeze_smollm3_date
        self.stage2_bridge = str(stage2_bridge)
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.presence_penalty = float(presence_penalty)
        self.sampling_seed = int(sampling_seed)
        self.device = "cpu"
        self.tok = MockTokenizer(is_smollm3=self.is_smollm3)
        self.eos_ids = {2, 128001, 248044, 248046}
        self.last_cont_prefix: str = ""

    def _decode_raw(
        self, prompt_str: str, max_new_tokens: int, log_entropies: bool = False
    ) -> dict[str, Any]:
        """Simulates deterministic dual-mode decoding across thinking caps, probes, and answers."""
        # Record continuation prompts containing P_TERM for Gate 3 verification
        if P_TERM in prompt_str:
            self.last_cont_prefix = prompt_str

        # Case 1: Thinking mode stage 1 without "</think>" yet -> simulate truncation at budget_b <= 250
        if prompt_str.rstrip().endswith("<think>") and max_new_tokens <= 250:
            words = ["Let", "us", "carefully", "derive", "each", "constraint", "step", "by", "step."]
            n_toks = max_new_tokens
            text = " ".join(words * ((n_toks // len(words)) + 1))
            return {
                "raw_text": text,
                "total_gen_tokens": n_toks,
                "content_tokens": n_toks,
                "hit_eos": False,
                "step_entropies": [0.9] * n_toks if log_entropies else [],
                "latency_ms": 1.5,
            }

        # Case 2: B1b unbounded thinking (max_new_tokens == 2048)
        if prompt_str.rstrip().endswith("<think>") and max_new_tokens > 250:
            return {
                "raw_text": "Step 1: analyze problem. Step 2: compute result.\n</think>\nFinal response text without commas.<|im_end|>",
                "total_gen_tokens": 96,
                "content_tokens": 95,
                "hit_eos": True,
                "step_entropies": [],
                "latency_ms": 2.0,
            }

        # Case 3: Gate-2 32-token non-thinking probe on open-ended / IFEval prompt (no EOS at 32 tokens)
        if log_entropies and max_new_tokens == 32 and not prompt_str.endswith(("Answer: ", "#### ")):
            return {
                "raw_text": "Here is the first part of a detailed multi-sentence response that continues past thirty-two tokens",
                "total_gen_tokens": 32,
                "content_tokens": 32,
                "hit_eos": False,
                "step_entropies": [0.45] * 32,
                "latency_ms": 0.8,
            }

        # Case 4: Continuation of non-EOS Gate-2 fast probe (complete_fast_probe up to 1024 tokens)
        if "Here is the first part of a detailed multi-sentence response" in prompt_str:
            return {
                "raw_text": " and completes cleanly with a full paragraph satisfying the user's request.<|im_end|>",
                "total_gen_tokens": 24,
                "content_tokens": 23,
                "hit_eos": True,
                "step_entropies": [],
                "latency_ms": 0.7,
            }

        # Case 5: Math / MC / Stage-2 post-</think> answer generation
        if prompt_str.endswith("#### "):
            return {
                "raw_text": "42<|im_end|>",
                "total_gen_tokens": 3,
                "content_tokens": 2,
                "hit_eos": True,
                "step_entropies": [0.15, 0.10] if log_entropies else [],
                "latency_ms": 0.5,
            }
        if prompt_str.endswith("Answer: "):
            return {
                "raw_text": "(C)<|im_end|>",
                "total_gen_tokens": 3,
                "content_tokens": 2,
                "hit_eos": True,
                "step_entropies": [0.20, 0.12] if log_entropies else [],
                "latency_ms": 0.5,
            }
        return {
            "raw_text": "clean compliant response text generated after thinking.<|im_end|>",
            "total_gen_tokens": 44,
            "content_tokens": 43,
            "hit_eos": True,
            "step_entropies": [0.3] * 10 if log_entropies else [],
            "latency_ms": 1.0,
        }


def build_smoke_12(
    eval_path: pathlib.Path,
    out_paths: list[pathlib.Path],
) -> list[dict[str, Any]]:
    """Slices 2 items per eval_450 category (12 items total) into smoke_12.jsonl."""
    rows = [json.loads(line) for line in eval_path.read_text(encoding="utf-8").splitlines() if line]
    smoke_items: list[dict[str, Any]] = []
    for sl in SLICE_ORDER:
        sl_rows = [r for r in rows if r["slice"] == sl][:2]
        assert len(sl_rows) == 2, f"Expected 2 items for slice {sl}, found {len(sl_rows)}"
        smoke_items.extend(sl_rows)

    assert len(smoke_items) == 12
    payload = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in smoke_items)
    for p in out_paths:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(payload, encoding="utf-8")
    return smoke_items


_TURN2_BRIDGE_MARKER = "Now provide the complete final response to my first message above"
_TRAILING_REFLECTION_RE = re.compile(
    r"\n\s*(?:Wait,|Let's\b|However,|Then there is a second)"
)


def _smoke_code_fingerprint() -> str:
    """Computes a stable hash over inference/grading code so --resume invalidates on logic changes."""
    hasher = hashlib.sha256()
    for rel in ("src/engine.py", "src/graders.py", "scripts/run_matrix.py"):
        p = ROOT / rel
        if p.is_file():
            hasher.update(rel.encode("utf-8"))
            hasher.update(p.read_bytes())
    return hasher.hexdigest()[:16]


def _audit_m2_a_final(a_fin: str, mode_key: str, uid: str) -> str | None:
    """Audits Stage-2 scored answers for wrapper or Turn-2 prefix leakage."""
    assert "[Reminder:" not in a_fin, (
        f"Leaked '[Reminder:' wrapper in {mode_key} a_final for {uid}: {a_fin!r}"
    )
    assert "Constraint check:" not in a_fin, (
        f"Leaked 'Constraint check:' wrapper in {mode_key} a_final for {uid}"
    )
    idx_bridge = a_fin.find(_TURN2_BRIDGE_MARKER)
    if idx_bridge == -1:
        return None
    assert idx_bridge >= 200, (
        f"Leaked Turn-2 user bridge near start of {mode_key} a_final for {uid}: {a_fin!r}"
    )
    assert _TRAILING_REFLECTION_RE.search(a_fin[:idx_bridge]), (
        f"Leaked Turn-2 user bridge in {mode_key} a_final for {uid}: {a_fin!r}"
    )
    return f"{uid}:{mode_key}@char{idx_bridge}"


def verify_gate_3_on_engine(
    engine: CBARRDualModeEngine,
    smoke_items: list[dict[str, Any]],
    out_cache_path: pathlib.Path,
    resume: bool = False,
    skip_live_reprobe: bool = False,
) -> dict[str, Any]:
    """Runs 12-item smoke suite and verifies all Phase 3 / W3 Verification Gate 3 conditions."""
    meta_path = out_cache_path.with_name(f"{out_cache_path.stem}_meta.json")
    cur_fp = _smoke_code_fingerprint()
    if resume and out_cache_path.exists():
        if meta_path.is_file():
            try:
                old_fp = json.loads(meta_path.read_text(encoding="utf-8")).get("code_fingerprint", "")
                if old_fp and old_fp != cur_fp:
                    out_cache_path.unlink()
                    meta_path.unlink()
            except Exception:
                pass
    else:
        if out_cache_path.exists():
            out_cache_path.unlink()
        if meta_path.exists():
            meta_path.unlink()

    cached_rows = cache_split_primitives(
        engine,
        smoke_items,
        out_cache_path,
        full_eval_modes=True,
        run_calib_tiers=True,
    )
    assert len(cached_rows) == 12, f"Expected 12 cached smoke rows, got {len(cached_rows)}"

    ifeval_rows = [r for r in cached_rows if r["item"]["dataset"] == "ifeval"]
    assert len(ifeval_rows) == 6, f"Expected 6 IFEval smoke rows, got {len(ifeval_rows)}"

    # Gate 3 Check 1: B0 and non-escalated Gate-2 IFEval outputs do not start with '#### '
    # and complete_fast_probe continues past 32 tokens without truncating at 32 tokens.
    for r in ifeval_rows:
        assert r["probe"]["ans_prefix"] == "", (
            f"IFEval item {r['item']['uid']} got non-empty probe ans_prefix: {r['probe']['ans_prefix']!r}"
        )
        assert not r["b0"]["a_final"].startswith("####"), (
            f"IFEval B0 output started with '#### ': {r['b0']['a_final'][:40]!r}"
        )
        assert not r["fast_done"]["a_final"].startswith("####"), (
            f"IFEval fast_done output started with '#### ': {r['fast_done']['a_final'][:40]!r}"
        )

    # Also explicitly test complete_fast_probe continuation when 32-token probe did not hit EOS
    sample_ife = ifeval_rows[0]["item"]["prompt"]
    g1_ife = run_gate1_lexical(sample_ife)
    if skip_live_reprobe:
        for r in ifeval_rows:
            if not r["probe"]["hit_eos"]:
                assert int(r["fast_done"]["T_total"]) > 32, (
                    f"Non-EOS 32-token probe failed to continue past 32 tokens: T_total={r['fast_done']['T_total']}"
                )
    else:
        probe_ife = engine.run_gate2_fast_probe(sample_ife, g1=g1_ife, probe_tokens=32)
        completed_ife = engine.complete_fast_probe(probe_ife, max_ans_tokens=1024)
        assert not completed_ife["a_final"].startswith("####")
        if not probe_ife["hit_eos"]:
            assert completed_ife["T_total"] > 32, (
                f"Non-EOS 32-token probe failed to continue past 32 tokens: T_total={completed_ife['T_total']}"
            )

    # Gate 3 Check 2: M2 truncated traces contain '\nOkay, I think I have finished thinking.\n</think>\n'
    # inside the context prompt, while a_final under post_stripped contains zero leaked '[Reminder: ...]' text.
    close_block, vis_prefix = _build_reanchor_block(
        truncated=True,
        anchor_clause=g1_ife.anchor_clause or "Respond in lowercase.",
        anchor_locus="post_stripped",
    )
    assert f"{P_TERM}\n</think>\n" in close_block, (
        f"Expected P_TERM + </think> in close_block, got: {close_block!r}"
    )
    assert vis_prefix == "", f"post_stripped vis_prefix must be empty, got: {vis_prefix!r}"

    trailing_bridge_quotes: list[str] = []
    for r in cached_rows:
        uid = str(r["item"]["uid"])
        for k in ("m2_b64", "m2_b128", "m2_b256", "m2_b256_direct"):
            quote_note = _audit_m2_a_final(r[k]["a_final"], k, uid)
            if quote_note:
                trailing_bridge_quotes.append(quote_note)
        # Verify Patch D13: T_probe + T_think <= 250 on m2_b256 and m2_b256_direct
        assert int(r["probe"]["T_probe"]) + int(r["m2_b256"]["T_think"]) <= 250
        assert int(r["m2_b256_direct"]["T_think"]) <= 250

    if trailing_bridge_quotes:
        print(
            "[WARN] Gate 3 trailing paradox/CoT reflection quoted Turn-2 bridge "
            f"(response still opened cleanly without prefix echo): {trailing_bridge_quotes}",
            flush=True,
        )

    # Gate 3 Check 3: SmolLM3-3B rendered prompts show frozen 'Today Date: 01 November 2026'
    is_smol = bool(getattr(engine, "is_smollm3", "smollm3" in str(getattr(engine, "model_id", "")).lower()))
    if is_smol:
        if hasattr(engine, "build_prompt_prefix"):
            rendered_think = engine.build_prompt_prefix("Solve 2+2.", enable_thinking=True)
            rendered_nothink = engine.build_prompt_prefix("Solve 2+2.", enable_thinking=False)
        else:
            # Lightweight tokenizer-only verification after multi-GPU sharded smoke merge
            stub = object.__new__(CBARRDualModeEngine)
            stub.model_id = engine.model_id
            stub.is_smollm3 = True
            stub.is_nemotron = False
            stub.is_qwen4 = False
            stub.uses_system_think_toggle = True
            stub.freeze_smollm3_date = "01 November 2026"
            stub.reasoning_effort = None
            stub.tok = engine.tok
            rendered_think = stub.build_prompt_prefix("Solve 2+2.", enable_thinking=True)
            rendered_nothink = stub.build_prompt_prefix("Solve 2+2.", enable_thinking=False)
        assert "Today Date: 01 November 2026" in rendered_think, (
            f"Missing frozen Today Date in SmolLM3 thinking prompt: {rendered_think!r}"
        )
        assert "Today Date: 01 November 2026" in rendered_nothink, (
            f"Missing frozen Today Date in SmolLM3 non-thinking prompt: {rendered_nothink!r}"
        )

    prov = get_version_provenance(ROOT)
    meta_path.write_text(
        json.dumps(
            {
                "code_fingerprint": cur_fp,
                "code_version": prov["code_version"],
                "git_rev": prov["git_rev"],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return {
        "model": engine.model_id,
        "code_version": prov["code_version"],
        "git_rev": prov["git_rev"],
        "n_items": len(cached_rows),
        "gate3_no_hash_prefix_on_ifeval": True,
        "gate3_no_32tok_truncation": True,
        "gate3_p_term_and_zero_reminder_leak": True,
        "gate3_trailing_bridge_quotes": trailing_bridge_quotes,
        "gate3_smollm3_frozen_date": is_smol,
        "d13_delib_le_250_verified": True,
        "cache_path": str(out_cache_path),
    }


def _run_smoke_sharded_live(
    model_id: str,
    smoke_items: list[dict[str, Any]],
    out_dir: pathlib.Path,
    cache_out: pathlib.Path,
    args: argparse.Namespace,
) -> dict[str, Any] | None:
    """Shards live-GPU 12-item smoke evaluation across all available CUDA GPUs; returns Gate-3 dict or None to fall back."""
    import os
    import shutil
    import subprocess
    import time
    from scripts.gpu_pool import prewarm_hf_model_weights, select_worker_gpu_slots
    from scripts.run_matrix import _TokenizerOnlyEngine

    if not args.live_gpu or args.num_shards > 1 or str(args.shards).strip().lower() == "1":
        return None
    try:
        import torch

        if not torch.cuda.is_available():
            return None
    except Exception:
        return None

    # Invalidate stale cache if fingerprint changed so shards start cleanly
    meta_path = cache_out.with_name(f"{cache_out.stem}_meta.json")
    cur_fp = _smoke_code_fingerprint()
    existing_by_uid: dict[str, dict[str, Any]] = {}
    if args.resume and cache_out.is_file():
        stale = False
        if meta_path.is_file():
            try:
                old_fp = json.loads(meta_path.read_text(encoding="utf-8")).get("code_fingerprint", "")
                if old_fp and old_fp != cur_fp:
                    stale = True
            except Exception:
                pass
        if stale:
            cache_out.unlink(missing_ok=True)
            meta_path.unlink(missing_ok=True)
        else:
            for ln in cache_out.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    try:
                        rec = json.loads(ln)
                        existing_by_uid[str(rec["item"]["uid"])] = rec
                    except Exception:
                        pass

    remaining = [it for it in smoke_items if str(it["uid"]) not in existing_by_uid]
    if not remaining:
        tok_eng = _TokenizerOnlyEngine(model_id)
        return verify_gate_3_on_engine(tok_eng, smoke_items, cache_out, resume=True, skip_live_reprobe=True)

    cands = [x.strip() for x in str(args.gpu_ids or "").split(",") if x.strip()] or None
    if cands is None:
        vis_env = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
        if vis_env:
            cands = [x.strip() for x in vis_env.split(",") if x.strip()]
    slots = select_worker_gpu_slots(
        model_id,
        candidate_ids=cands,
        workers_per_gpu=str(args.workers_per_gpu or "auto"),
        max_gpus=8,
        stage="smoke",
    )
    if str(args.shards).strip().lower() == "auto":
        n_workers = min(len(slots), len(remaining))
    else:
        n_workers = min(max(1, int(args.shards)), len(slots), len(remaining))
    if n_workers < 2:
        return None

    tag = model_id.replace("/", "__")
    shard_dir = out_dir / "shards" / f"smoke_{tag}"
    shutil.rmtree(shard_dir, ignore_errors=True)
    shard_dir.mkdir(parents=True, exist_ok=True)
    prewarmed = prewarm_hf_model_weights(model_id)
    chosen_slots = slots[:n_workers]
    print(
        f"[smoke] Parallelizing {len(remaining)}/{len(smoke_items)} item(s) for {model_id} "
        f"across {n_workers} GPU worker(s) on slots {chosen_slots}",
        flush=True,
    )

    procs: list[tuple[int, str, subprocess.Popen[str]]] = []
    for s_idx, slot in enumerate(chosen_slots):
        cmd = [
            sys.executable,
            str(pathlib.Path(__file__).resolve()),
            "--eval-path",
            str(args.eval_path),
            "--models",
            model_id,
            "--out-dir",
            str(out_dir),
            "--device",
            str(args.device),
            "--dtype",
            str(args.dtype),
            "--live-gpu",
            "--shard-idx",
            str(s_idx),
            "--num-shards",
            str(n_workers),
        ]
        if args.resume:
            cmd.append("--resume")
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = slot.replace("+", ",")
        env["TOKENIZERS_PARALLELISM"] = "false"
        env["PYTHONUNBUFFERED"] = "1"
        if prewarmed:
            env["HF_HUB_OFFLINE"] = "1"
        procs.append((s_idx, slot, subprocess.Popen(cmd, env=env)))
        if s_idx + 1 < n_workers:
            time.sleep(1.5)

    failed: list[tuple[int, int]] = []
    for s_idx, _slot, p in procs:
        rc = p.wait()
        if rc != 0:
            failed.append((s_idx, rc))
    if failed:
        raise RuntimeError(f"[smoke] Sharded workers failed for {model_id}: {failed}")

    merged_by_uid = dict(existing_by_uid)
    for s_idx in range(n_workers):
        sp = shard_dir / f"shard_{s_idx}_of_{n_workers}.jsonl"
        if sp.is_file():
            for ln in sp.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    rec = json.loads(ln)
                    merged_by_uid[str(rec["item"]["uid"])] = rec

    ordered_lines = [
        json.dumps(merged_by_uid[str(it["uid"])], ensure_ascii=False)
        for it in smoke_items
        if str(it["uid"]) in merged_by_uid
    ]
    tmp_cache = cache_out.with_suffix(".jsonl.tmp")
    tmp_cache.write_text("\n".join(ordered_lines) + "\n", encoding="utf-8")
    tmp_cache.replace(cache_out)
    shutil.rmtree(shard_dir, ignore_errors=True)

    tok_eng = _TokenizerOnlyEngine(model_id)
    return verify_gate_3_on_engine(tok_eng, smoke_items, cache_out, resume=True, skip_live_reprobe=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 3 12-example pipeline smoke test.")
    parser.add_argument(
        "--eval-path",
        type=str,
        default="data/eval_450.jsonl",
        help="Path to frozen eval_450.jsonl",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["Qwen/Qwen3.5-4B", "HuggingFaceTB/SmolLM3-3B"],
        help="Models to test",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="outputs",
        help="Output directory for smoke caches and gate3 report",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Target device ('auto', 'cuda', 'mps', 'cpu', or 'cuda:N')",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="auto",
        help="Floating dtype ('auto', 'bfloat16', 'float16', 'float32')",
    )
    parser.add_argument(
        "--live-gpu",
        action="store_true",
        help="Load full HuggingFace model checkpoints instead of deterministic smoke harness",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse completed smoke rows on disk when engine/grader code fingerprint matches",
    )
    parser.add_argument(
        "--check-cached",
        action="store_true",
        help="Exit 0 immediately if all requested models have valid cached Gate-3 reports, else exit 1.",
    )
    parser.add_argument("--shards", type=str, default="auto", help="Parallel GPU shards for --live-gpu ('auto' or int)")
    parser.add_argument("--workers-per-gpu", type=str, default="auto", help="Workers per GPU ('auto', 'max', or int)")
    parser.add_argument("--gpu-ids", type=str, default="", help="Optional comma-separated candidate GPU IDs")
    parser.add_argument("--shard-idx", type=int, default=0, help="Internal worker shard index")
    parser.add_argument("--num-shards", type=int, default=1, help="Internal worker shard count")
    args = parser.parse_args()

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    eval_path = pathlib.Path(args.eval_path)
    summary_path = out_dir / "smoke_test_gate3_report.json"

    reused: list[dict[str, Any]] = []
    if ((args.live_gpu and args.resume) or args.check_cached) and summary_path.is_file():
        try:
            cur_fp = _smoke_code_fingerprint()
            prior_rep = json.loads(summary_path.read_text(encoding="utf-8"))
            rep_by_m = {str(r.get("model")): r for r in prior_rep if isinstance(r, dict)}
            all_valid = True
            cand_reused = []
            for model_id in args.models:
                tag = model_id.replace("/", "__")
                c_out = out_dir / f"smoke_12_{tag}.jsonl"
                m_out = out_dir / f"smoke_12_{tag}_meta.json"
                if not (c_out.is_file() and m_out.is_file() and model_id in rep_by_m):
                    all_valid = False
                    break
                meta = json.loads(m_out.read_text(encoding="utf-8"))
                n_lines = sum(1 for ln in c_out.read_text(encoding="utf-8").splitlines() if ln.strip())
                r_ent = rep_by_m[model_id]
                if (
                    meta.get("code_fingerprint") != cur_fp
                    or n_lines != 12
                    or not r_ent.get("gate3_no_hash_prefix_on_ifeval")
                    or not r_ent.get("gate3_no_32tok_truncation")
                    or not r_ent.get("gate3_p_term_and_zero_reminder_leak")
                    or not r_ent.get("d13_delib_le_250_verified")
                ):
                    all_valid = False
                    break
                cand_reused.append(r_ent)
            if all_valid and len(cand_reused) == len(args.models):
                reused = cand_reused
        except Exception:
            reused = []

    if args.check_cached:
        sys.exit(0 if len(reused) == len(args.models) else 1)

    out_smoke_paths = [
        pathlib.Path("/tmp/smoke_12.jsonl"),
        out_dir / "smoke_12.jsonl",
    ]
    smoke_items = build_smoke_12(eval_path, out_smoke_paths)

    if args.live_gpu and args.resume and len(reused) == len(args.models):
        print(
            f"[smoke] All {len(reused)} model(s) already passed Gate 3 for fingerprint={_smoke_code_fingerprint()}; skipping GPU reload.",
            flush=True,
        )
        print(banner(f"Phase 3 (W3) 12-Example Pipeline Smoke Test: {hl('PASSED (CACHED)', 'green')}", "green"))
        print(json.dumps(reused, indent=2), flush=True)
        return

    if args.num_shards > 1:
        # Worker mode: compute assigned strided subset of smoke_items on this GPU slot and exit.
        model_id = args.models[0]
        tag = model_id.replace("/", "__")
        cache_out = out_dir / f"smoke_12_{tag}.jsonl"
        shard_path = out_dir / "shards" / f"smoke_{tag}" / f"shard_{args.shard_idx}_of_{args.num_shards}.jsonl"
        shard_path.parent.mkdir(parents=True, exist_ok=True)
        extra_existing: dict[str, dict[str, Any]] = {}
        if args.resume and cache_out.is_file():
            for ln in cache_out.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    try:
                        rec = json.loads(ln)
                        extra_existing[str(rec["item"]["uid"])] = rec
                    except Exception:
                        pass
        my_items = smoke_items[args.shard_idx :: args.num_shards]
        if args.live_gpu:
            device, dtype = resolve_device_and_dtype(args.device, args.dtype)
            engine = CBARRDualModeEngine(model_id, device=device, dtype=dtype)
        else:
            engine = MockDualModeEngine(model_id)
        cache_split_primitives(
            engine,
            my_items,
            shard_path,
            full_eval_modes=True,
            run_calib_tiers=True,
            extra_existing=extra_existing,
        )
        return

    results = []
    for model_id in args.models:
        tag = model_id.replace("/", "__")
        cache_out = out_dir / f"smoke_12_{tag}.jsonl"
        sharded_res = _run_smoke_sharded_live(model_id, smoke_items, out_dir, cache_out, args)
        if sharded_res is not None:
            results.append(sharded_res)
            continue
        if args.live_gpu:
            device, dtype = resolve_device_and_dtype(args.device, args.dtype)
            print(f"[smoke] Loading {model_id} on device={device} dtype={dtype}", flush=True)
            engine = CBARRDualModeEngine(model_id, device=device, dtype=dtype)
        else:
            engine = MockDualModeEngine(model_id)
        res = verify_gate_3_on_engine(engine, smoke_items, cache_out, resume=args.resume)
        results.append(res)
        if args.live_gpu:
            import gc
            from scripts.run_matrix import _release_accelerator_cache

            dev_name = str(getattr(engine, "device", "cpu"))
            del engine
            gc.collect()
            _release_accelerator_cache(dev_name)

    summary_path = out_dir / "smoke_test_gate3_report.json"
    summary_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(banner(f"Phase 3 (W3) 12-Example Pipeline Smoke Test: {hl('PASSED', 'green')}", "green"))
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
