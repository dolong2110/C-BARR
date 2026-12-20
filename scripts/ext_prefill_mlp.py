"""Optional Workstream W7: 2-Layer Prefill Hidden-State MLP Probe vs. Gate-2 Escalation."""
from __future__ import annotations

import argparse
import gc
import hashlib
import inspect
import json
import os
import pathlib
import re
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_matrix import _regrade_cached_gsm8k_row, resolve_device_and_dtype
from src.engine import (
    ensure_qwen35_device_safe_kernels,
    is_qwen4_model,
    load_hf_tokenizer_and_model,
    resolve_model_input_device,
    run_gate1_lexical,
)
from src.metrics import evaluate_system_table
from src.routers import (
    _gate2_target_label,
    _get_slow_rec,
    select_cost_aware_tau,
    select_tiered_budget,
)

_PRECISION_RULE_PREFIXES = ("detectable_format:json", "detectable_format:title", "detectable_format:constrained", "change_case:", "punctuation:")
_PRECISION_RULE_IDS = {
    "keywords:existence",
    "keywords:forbidden_words",
    "keywords:letter_frequency",
    "detectable_content:postscript",
    "detectable_content:number_placeholders",
    "detectable_format:json_format",
    "detectable_format:title",
    "detectable_format:constrained_response",
    "change_case:english_capital",
    "change_case:english_lowercase",
    "change_case:capital_word_frequency",
    "punctuation:no_comma",
    "startend:end_checker",
    "language:response_language",
    "combination:repeat_prompt",
}
_PLANNING_RULE_IDS = {
    "length_constraints:number_words",
    "length_constraints:number_sentences",
    "length_constraints:number_paragraphs",
    "length_constraints:nth_paragraph_first_word",
    "detectable_format:number_bullet_lists",
    "detectable_format:number_highlighted_sections",
    "detectable_format:multiple_sections",
    "keywords:frequency",
    "startend:quotation",
    "combination:two_responses",
}

_IFEVAL_PARAPHRASE_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bYour\s+(?:entire\s+)?(?:response|answer|reply)\s+must\b", re.IGNORECASE), "The generated output ought to"),
    (re.compile(r"\bwithout\s+using\b", re.IGNORECASE), "avoiding any inclusion of"),
    (re.compile(r"\b(?:do not|don't|never)\s+(?:use|include|mention)\b", re.IGNORECASE), "steer clear of employing"),
    (re.compile(r"\bat least\s+(\d+)\s+words?\b", re.IGNORECASE), r"a minimum length of \1 words"),
    (re.compile(r"\b(?:less|fewer)\s+than\s+(\d+)\s+words?\b", re.IGNORECASE), r"strictly under \1 words"),
    (re.compile(r"\bat least\s+(\d+)\s+sentences?\b", re.IGNORECASE), r"no fewer than \1 sentences"),
    (re.compile(r"\bat least\s+(\d+)\s+paragraphs?\b", re.IGNORECASE), r"no fewer than \1 paragraphs"),
    (re.compile(r"\bin\s+(?:all\s+)?(?:capital|uppercase)\s+letters?\b", re.IGNORECASE), "exclusively in uppercase script"),
    (re.compile(r"\bin\s+(?:all\s+)?lowercase(?:\s+letters?)?\b", re.IGNORECASE), "exclusively in lowercase script"),
    (re.compile(r"\bno\s+commas?\b", re.IGNORECASE), "omitting every comma character"),
    (re.compile(r"\bin\s+(?:valid\s+)?json\s+format\b", re.IGNORECASE), "serialized in structured object notation"),
    (re.compile(r"\bbullet\s+points?\b", re.IGNORECASE), "itemized list markers"),
    (re.compile(r"\bdouble\s+(?:quotation\s+marks|quotes)\b", re.IGNORECASE), "enclosing speech delimiters"),
)


def paraphrase_ifeval_prompt(prompt: str) -> str:
    """Applies deterministic IFEval++-style lexical paraphrasing preserving constraint semantics."""
    out = prompt
    for pat, repl in _IFEVAL_PARAPHRASE_RULES:
        out = pat.sub(repl, out)
    return out


def verify_paraphrase_preserves_constraints(item: dict[str, Any], rewritten: str) -> bool:
    """Verifies that an LLM paraphrase retains numeric targets and required/forbidden literals from kwargs."""
    txt = str(rewritten or "").strip()
    if len(txt) < 12:
        return False
    low = txt.lower()
    kwargs_list = item.get("kwargs") or []
    for kw in kwargs_list:
        if not isinstance(kw, dict):
            continue
        for k, v in kw.items():
            if v is None or v == "":
                continue
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                iv = int(v)
                if iv > 0 and str(iv) not in txt:
                    return False
            elif isinstance(v, str) and k in ("keyword", "forbidden_word", "letter", "end_phrase", "postscript_marker", "first_word"):
                if v.lower() not in low:
                    return False
            elif isinstance(v, list):
                for elem in v:
                    if isinstance(elem, str) and elem.strip() and elem.lower() not in low:
                        return False
    return True


def _mock_llm_paraphrase(prompt: str) -> str:
    """Deterministic semantic-style mock paraphrase used under --mock."""
    base = paraphrase_ifeval_prompt(prompt)
    return (
        "Please fulfill the following request in your own words while honoring every requirement: "
        + base.replace("Write ", "Compose ").replace("write ", "compose ")
    )


def _pick_freest_device(model_id: str, stage: str = "mlp") -> str:
    """Picks the freest CUDA GPU with enough free VRAM for single-process runs (avoids busy cuda:0)."""
    try:
        from scripts.gpu_pool import select_worker_gpu_slots

        vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
        cands = [x.strip() for x in vis.split(",") if x.strip()] or None
        slots = select_worker_gpu_slots(
            model_id,
            candidate_ids=cands,
            workers_per_gpu="1",
            max_gpus=8,
            wait_timeout_sec=1800,
            stage=stage,
        )
        if slots:
            if "," in slots[0]:
                # Multi-GPU composite slot (e.g., Qwen4-35B-A3B across 2+ cards): let load_hf_tokenizer_and_model shard via device_map="auto".
                return "cuda"
            if slots[0].isdigit():
                # If CUDA_VISIBLE_DEVICES is set, PyTorch indexes relative to visible list.
                if cands and slots[0] in cands:
                    return f"cuda:{cands.index(slots[0])}"
                return f"cuda:{slots[0]}"
    except Exception:
        pass
    return "auto"


def generate_or_load_llm_paraphrases(
    eval_rows: list[dict[str, Any]],
    cache_path: pathlib.Path,
    *,
    paraphraser_model: str = "Qwen/Qwen3.5-9B",
    mock: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Generates (or loads cached) LLM semantic paraphrases for eval_450 using a frozen non-thinking LLM."""
    existing: dict[str, dict[str, Any]] = {}
    if cache_path.is_file():
        for rec in _load_jsonl(cache_path):
            existing[str(rec["uid"])] = rec

    todo = [r for r in eval_rows if str(r["item"]["uid"]) not in existing]
    if todo:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        if mock:
            with cache_path.open("a", encoding="utf-8") as fh:
                for r in todo:
                    item = r["item"]
                    rew = _mock_llm_paraphrase(str(item["prompt"]))
                    rec = {
                        "uid": str(item["uid"]),
                        "paraphraser": "mock",
                        "paraphrased_prompt": rew,
                        "verified_preserved": verify_paraphrase_preserves_constraints(item, rew),
                    }
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    existing[rec["uid"]] = rec
        else:
            from scripts.run_matrix import _build_engine, _release_accelerator_cache

            offline = os.environ.get("HF_HUB_OFFLINE", "").lower() in ("1", "true", "yes")
            eff_dev = _pick_freest_device(paraphraser_model, stage="matrix")
            print(
                f"[llm_paraphrase] Loading {paraphraser_model} on {eff_dev} to rewrite {len(todo)}/{len(eval_rows)} prompts...",
                flush=True,
            )
            engine = _build_engine(
                paraphraser_model, eff_dev, use_mock=False, dtype_arg="auto", local_files_only=offline
            )
            try:
                with cache_path.open("a", encoding="utf-8") as fh:
                    t0 = time.perf_counter()
                    for idx, r in enumerate(todo, start=1):
                        item = r["item"]
                        orig_p = str(item["prompt"]).strip()
                        inst_prompt = (
                            "Rewrite the following user prompt using completely different, natural wording "
                            "and sentence structure (avoid copying stock formatting phrases like 'no commas', "
                            "'at least N words', 'bullet points', or 'in JSON format' verbatim), while keeping "
                            "EVERY numeric count, exact required/forbidden word, symbol, and underlying task "
                            "100% identical in meaning. Output ONLY the rewritten prompt with no preamble.\n\n"
                            f"Original prompt:\n{orig_p}"
                        )
                        raw = engine.run_direct_non_thinking(inst_prompt, max_new_tokens=512)
                        cand = str(raw.get("a_final", "")).strip()
                        # Strip accidental markdown code fences or leading quotes
                        cand = re.sub(r"^```[^\n]*\n|\n```$", "", cand).strip().strip('"').strip()
                        preserved = verify_paraphrase_preserves_constraints(item, cand)
                        if not cand or len(cand) < 12:
                            cand = paraphrase_ifeval_prompt(orig_p)
                            preserved = verify_paraphrase_preserves_constraints(item, cand)
                        rec = {
                            "uid": str(item["uid"]),
                            "paraphraser": paraphraser_model,
                            "paraphrased_prompt": cand,
                            "verified_preserved": bool(preserved),
                        }
                        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        fh.flush()
                        existing[rec["uid"]] = rec
                        if idx == 1 or idx % 10 == 0 or idx == len(todo):
                            el = time.perf_counter() - t0
                            eta = (el / idx) * (len(todo) - idx)
                            print(
                                f"[llm_paraphrase] {idx}/{len(todo)} rewritten (elapsed={el:.0f}s, eta={eta:.0f}s)",
                                flush=True,
                            )
                        if idx % 32 == 0:
                            _release_accelerator_cache(str(getattr(engine, "device", "cpu")))
            finally:
                dev_s = str(getattr(engine, "device", "cpu"))
                del engine
                _release_accelerator_cache(dev_s)

    para_rows: list[dict[str, Any]] = []
    n_ifeval = 0
    n_ifeval_preserved = 0
    for r in eval_rows:
        uid = str(r["item"]["uid"])
        rec = existing[uid]
        para_rows.append({"item": {**r["item"], "prompt": str(rec["paraphrased_prompt"])}})
        if r["item"].get("instruction_id_list"):
            n_ifeval += 1
            if rec.get("verified_preserved"):
                n_ifeval_preserved += 1
    meta = {
        "paraphraser_model": "mock" if mock else paraphraser_model,
        "cache_path": str(cache_path),
        "n_total": len(eval_rows),
        "n_ifeval": n_ifeval,
        "n_ifeval_verified_preserved": n_ifeval_preserved,
        "verified_preservation_pct": 100.0 * n_ifeval_preserved / max(1, n_ifeval),
    }
    return para_rows, meta


def _constraint_targets(row: dict[str, Any]) -> tuple[int, int]:
    """Returns ground-truth (is_precision, is_planning) labels from item schema or Gate-1 fallback."""
    item = row.get("item", row)
    inst_ids = item.get("instruction_id_list")
    if isinstance(inst_ids, list) and inst_ids:
        y_prec = int(any(i in _PRECISION_RULE_IDS for i in inst_ids))
        y_plan = int(any(i in _PLANNING_RULE_IDS for i in inst_ids))
        return y_prec, y_plan
    g1 = run_gate1_lexical(str(item.get("prompt", "")))
    return int(g1.phi_prec), int(g1.phi_plan)


def _load_jsonl(path: pathlib.Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


class PrefillMLPProbe(nn.Module):
    """Lightweight 2-layer MLP classifier over frozen mid-layer prefill hidden states."""

    def __init__(self, in_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class MultiHeadPrefillProbe(nn.Module):
    """Shared prefill encoder with Gate-2 escalation head and auxiliary [phi_prec, phi_plan] head."""

    def __init__(self, in_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
        )
        self.escalation_head = nn.Linear(hidden_dim, 1)
        self.constraint_head = nn.Linear(hidden_dim, 2)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.trunk(x)
        return self.escalation_head(h).squeeze(-1), self.constraint_head(h)


def _mock_prefill_features(
    rows: list[dict[str, Any]],
    dim: int = 64,
    semantic_rows: list[dict[str, Any]] | None = None,
) -> np.ndarray:
    """Deterministic mock embeddings capturing prompt identity + invariant constraint subspace."""
    feats = np.zeros((len(rows), dim), dtype=np.float32)
    ref_rows = semantic_rows if semantic_rows is not None else rows
    for i, (r, ref_r) in enumerate(zip(rows, ref_rows)):
        h = hashlib.sha256(r["item"]["prompt"].encode("utf-8")).digest()
        seed_int = int.from_bytes(h[:8], "little")
        rng = np.random.default_rng(seed_int)
        feats[i] = rng.normal(0.0, 1.0, size=dim).astype(np.float32)
        if dim >= 4:
            y_prec, y_plan = _constraint_targets(ref_r)
            feats[i, 0] += 2.2 * (1.0 if y_prec else -1.0)
            feats[i, 1] += 2.2 * (1.0 if y_plan else -1.0)
    return feats


def _resolve_decoder_layers(model: Any) -> Any | None:
    """Resolves decoder layers across causal/multimodal/hybrid HF wrappers (Qwen3.5, Qwen3, SmolLM3, NemotronH)."""
    for root in (getattr(model, "model", None), getattr(model, "backbone", None), model):
        if root is None:
            continue
        layers = getattr(root, "layers", None)
        if layers is not None and len(layers) > 0:
            return layers
        lm = getattr(root, "language_model", None)
        if lm is not None:
            layers = getattr(lm, "layers", None)
            if layers is not None and len(layers) > 0:
                return layers
    return None


def _pool_prefill_last_token_state(h_tensor: torch.Tensor, text_cfg: Any) -> np.ndarray:
    """Extracts last-token vector, collapsing Qwen4 multi-stream hyper-connections / GatedResidual streams -> H."""
    hidden_size = int(getattr(text_cfg, "hidden_size", 0) or 0)
    if h_tensor.ndim == 4:
        # Handle either [B, n_streams, S, H] or [B, S, n_streams, H]
        if hidden_size > 0 and h_tensor.shape[-1] == hidden_size and h_tensor.shape[1] <= 16:
            vec = h_tensor[0, :, -1, :].float().mean(dim=0)
        else:
            vec = h_tensor[0, -1, :, :].float().mean(dim=0)
        return vec.cpu().numpy()
    vec = h_tensor[0, -1, :].float()
    if hidden_size > 0 and vec.numel() > hidden_size and vec.numel() % hidden_size == 0:
        n_streams = vec.numel() // hidden_size
        vec = vec.view(n_streams, hidden_size).mean(dim=0)
    return vec.cpu().numpy()


def _extract_hf_prefill_features(
    model_id: str,
    rows: list[dict[str, Any]],
    layer_idx: int | None = None,
    prompt_override: list[str] | None = None,
) -> np.ndarray:
    offline = os.environ.get("HF_HUB_OFFLINE", "").lower() in ("1", "true", "yes")
    low_id = model_id.lower()
    is_nem = "nemotron" in low_id
    is_q4 = is_qwen4_model(model_id)
    use_sys = ("smollm3" in low_id) or is_nem

    req_dev = _pick_freest_device(model_id, stage="mlp")
    dev, dt = resolve_device_and_dtype(req_dev, "auto")
    tok, model, device = load_hf_tokenizer_and_model(
        model_id,
        device=dev,
        dtype=dt,
        local_files_only=offline,
    )

    text_cfg = (
        model.config.get_text_config()
        if hasattr(model.config, "get_text_config")
        else getattr(model.config, "text_config", model.config)
    )
    n_layers = int(getattr(text_cfg, "num_hidden_layers", getattr(model.config, "num_hidden_layers", 32)))
    target_layer = n_layers // 2 if layer_idx is None else layer_idx
    layers = _resolve_decoder_layers(model)
    use_hook = (
        layers is not None
        and 1 <= target_layer <= len(layers)
        and target_layer < n_layers
    )

    vecs: list[np.ndarray] = []
    prompts = (
        prompt_override
        if prompt_override is not None
        else [r["item"]["prompt"] for r in rows]
    )
    try:
        has_logits_keep = "logits_to_keep" in inspect.signature(model.forward).parameters
    except Exception:
        has_logits_keep = False
    fwd_extra: dict[str, Any] = {"logits_to_keep": 1} if has_logits_keep else {}
    t0 = time.perf_counter()
    n_tot = len(prompts)
    in_device = resolve_model_input_device(model, fallback=device)
    with torch.no_grad():
        for idx, p_txt in enumerate(prompts, start=1):
            msgs: list[dict[str, str]] = []
            if use_sys:
                msgs.append({"role": "system", "content": "/no_think"})
            msgs.append({"role": "user", "content": p_txt})
            formatted = ""
            attempts = (
                [
                    {"enable_thinking": False, "reasoning_effort": "off"},
                    {"reasoning_effort": "off"},
                    {"enable_thinking": False},
                    {},
                ]
                if is_q4
                else [{"enable_thinking": False}, {}]
            )
            for kw in attempts:
                try:
                    formatted = tok.apply_chat_template(
                        msgs, tokenize=False, add_generation_prompt=True, **kw
                    )
                    break
                except (TypeError, ValueError):
                    continue
            if is_q4 or "nemotron" in str(model_id).lower():
                try:
                    inp = tok(formatted, return_tensors="pt", add_special_tokens=False).to(in_device)
                except TypeError:
                    inp = tok(formatted, return_tensors="pt").to(in_device)
            else:
                inp = tok(formatted, return_tensors="pt").to(in_device)
            if use_hook:
                captured: dict[str, torch.Tensor] = {}

                def _hook(_mod: Any, _inp: Any, out: Any) -> None:
                    captured["h"] = out[0] if isinstance(out, tuple) else out

                handle = layers[target_layer - 1].register_forward_hook(_hook)
                try:
                    _ = model(**inp, output_hidden_states=False, use_cache=False, **fwd_extra)
                finally:
                    handle.remove()
                h_tensor = captured["h"]
            else:
                out = model(**inp, output_hidden_states=True, use_cache=False, **fwd_extra)
                h_tensor = out.hidden_states[target_layer]
                del out
            h_vec = _pool_prefill_last_token_state(h_tensor, text_cfg)
            vecs.append(h_vec)
            del inp, h_tensor
            if idx % 250 == 0 or idx == n_tot:
                print(
                    f"[prefill_mlp] extracted {idx}/{n_tot} prefill hidden states ({time.perf_counter() - t0:.1f}s)",
                    flush=True,
                )
    del model, tok
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return np.vstack(vecs).astype(np.float32)


def _extract_hf_prefill_features_sharded(
    model_id: str,
    rows: list[dict[str, Any]],
    layer_idx: int | None = None,
    *,
    shards: str = "auto",
    workers_per_gpu: str = "auto",
    gpu_ids: str = "",
) -> np.ndarray:
    """Shards HF prefill hidden-state extraction across all available CUDA GPUs when >=2 slots are free."""
    import shutil
    import subprocess
    import tempfile

    if str(shards).strip().lower() == "1" or len(rows) < 16 or not torch.cuda.is_available():
        return _extract_hf_prefill_features(model_id, rows, layer_idx=layer_idx)

    from scripts.gpu_pool import prewarm_hf_model_weights, select_worker_gpu_slots

    cands = [x.strip() for x in str(gpu_ids or "").split(",") if x.strip()] or None
    if cands is None:
        vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
        if vis:
            cands = [x.strip() for x in vis.split(",") if x.strip()]
    slots = select_worker_gpu_slots(
        model_id,
        candidate_ids=cands,
        workers_per_gpu=str(workers_per_gpu or "auto"),
        max_gpus=8,
        stage="mlp",
    )
    if str(shards).strip().lower() == "auto":
        n_workers = min(len(slots), len(rows))
    else:
        n_workers = min(max(1, int(shards)), len(slots), len(rows))
    if n_workers < 2:
        return _extract_hf_prefill_features(model_id, rows, layer_idx=layer_idx)

    chosen_slots = slots[:n_workers]
    prewarmed = prewarm_hf_model_weights(model_id)
    print(
        f"[prefill_mlp] Sharding {len(rows)} prefill forwards for {model_id} across "
        f"{n_workers} GPU worker(s) on slots {chosen_slots}",
        flush=True,
    )
    prompts = [str(r["item"]["prompt"]) for r in rows]
    tmp_dir = pathlib.Path(tempfile.mkdtemp(prefix="cbarr_mlp_shards_"))
    try:
        procs: list[tuple[int, pathlib.Path, list[int], subprocess.Popen[str]]] = []
        for s_idx, slot in enumerate(chosen_slots):
            idxs = list(range(s_idx, len(prompts), n_workers))
            in_p = tmp_dir / f"in_{s_idx}.json"
            out_p = tmp_dir / f"out_{s_idx}.npy"
            in_p.write_text(json.dumps([prompts[i] for i in idxs], ensure_ascii=False), encoding="utf-8")
            cmd = [
                sys.executable,
                str(pathlib.Path(__file__).resolve()),
                "--model",
                model_id,
                "--layer",
                str(-1 if layer_idx is None else layer_idx),
                "--shards",
                "1",
                "--extract-worker-in",
                str(in_p),
                "--extract-worker-out",
                str(out_p),
            ]
            env = dict(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = slot.replace("+", ",")
            env["TOKENIZERS_PARALLELISM"] = "false"
            env["PYTHONUNBUFFERED"] = "1"
            if prewarmed:
                env["HF_HUB_OFFLINE"] = "1"
            procs.append((s_idx, out_p, idxs, subprocess.Popen(cmd, env=env)))
            if s_idx + 1 < n_workers:
                time.sleep(1.5)

        failed = []
        for s_idx, _out_p, _idxs, p in procs:
            rc = p.wait()
            if rc != 0:
                failed.append((s_idx, rc))
        if failed:
            raise RuntimeError(f"[prefill_mlp] Sharded extract workers failed: {failed}")

        first_arr = np.load(procs[0][1])
        merged = np.empty((len(prompts), first_arr.shape[1]), dtype=np.float32)
        for _s_idx, out_p, idxs, _p in procs:
            arr = np.load(out_p).astype(np.float32)
            for local_i, orig_i in enumerate(idxs):
                merged[orig_i] = arr[local_i]
        return merged
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _expected_feature_keys(rows_by_split: dict[str, list[dict[str, Any]]]) -> list[str]:
    return [
        f"{split_name}::{r['item'].get('uid', idx)}"
        for split_name, split_rows in rows_by_split.items()
        for idx, r in enumerate(split_rows)
    ]


def _cache_covers_keys(cache_path: pathlib.Path, expected_keys: list[str]) -> bool:
    if not expected_keys or not cache_path.is_file():
        return False
    try:
        with np.load(cache_path, allow_pickle=False) as npz:
            uids = list(npz["uids"].astype(str))
        idx_map = {k: i for i, k in enumerate(uids)}
        return all(k in idx_map for k in expected_keys)
    except Exception:
        return False


def _load_or_extract_cached_features(
    cache_path: pathlib.Path,
    rows_by_split: dict[str, list[dict[str, Any]]],
    extractor: Any,
    use_cache: bool = True,
) -> dict[str, np.ndarray]:
    """Loads per-split prefill vectors from disk .npz cache when UIDs match; otherwise extracts and writes .npz."""
    expected_keys = _expected_feature_keys(rows_by_split)
    if use_cache and _cache_covers_keys(cache_path, expected_keys):
        try:
            with np.load(cache_path, allow_pickle=False) as npz:
                uids = list(npz["uids"].astype(str))
                feats = npz["features"].astype(np.float32)
            idx_map = {k: i for i, k in enumerate(uids)}
            out: dict[str, np.ndarray] = {}
            for split_name, split_rows in rows_by_split.items():
                idxs = [
                    idx_map[f"{split_name}::{r['item'].get('uid', i)}"]
                    for i, r in enumerate(split_rows)
                ]
                out[split_name] = feats[idxs]
            return out
        except Exception:
            pass

    extracted = extractor(rows_by_split)
    if use_cache:
        all_vecs = np.vstack([extracted[k] for k in rows_by_split]).astype(np.float32)
        np.savez(
            cache_path,
            uids=np.array(expected_keys, dtype=np.str_),
            features=all_vecs,
        )
    return extracted


def _select_mlp_run(row: dict[str, Any], prob: float, tau: float, tau_h_high: float) -> dict[str, Any]:
    """Routes each item via Gate-1 regex cascade + zero-generation prefill MLP escalation."""
    prompt_str = row["item"]["prompt"]
    g1 = run_gate1_lexical(prompt_str)
    if g1.phi_prec == 1 and g1.phi_plan == 0 and g1.phi_sym == 0:
        return row["b0"]
    # Prefill MLP pays zero Gate-2 probe decoding tax (1.0 total call), so evaluate direct slow caps
    b_dir = select_tiered_budget(prompt_str, g1, None, tau_h_high)
    if g1.phi_plan == 1 or prob >= tau:
        return _get_slow_rec(row, b_dir, direct=True, prefix="m2")
    return row["b0"]


def _binary_metrics(y_true: list[int], y_pred: list[int]) -> dict[str, float]:
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)
    rec = tp / max(1, tp + fn)
    prec = tp / max(1, tp + fp)
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {"precision": 100.0 * prec, "recall": 100.0 * rec, "f1": 100.0 * f1, "n_pos": tp + fn}


def train_and_evaluate_prefill_mlp(
    seed_rows: list[dict[str, Any]],
    dev_rows: list[dict[str, Any]],
    eval_rows: list[dict[str, Any]],
    x_seed: np.ndarray,
    x_dev: np.ndarray,
    x_eval: np.ndarray,
    tau_h_high: float,
    seed: int = 42,
    epochs: int = 200,
    x_eval_para: np.ndarray | None = None,
    x_eval_llm_para: np.ndarray | None = None,
    eval_llm_para_rows: list[dict[str, Any]] | None = None,
    train_multihead: bool = True,
) -> dict[str, Any]:
    """Fits multi-head prefill probe on seed_60, tunes thresholds on dev_60, evaluates on eval_450 & paraphrases."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Standardize using seed split statistics only (zero leakage)
    mu = x_seed.mean(axis=0, keepdims=True)
    sigma = np.maximum(1e-5, x_seed.std(axis=0, keepdims=True))
    xs = torch.tensor((x_seed - mu) / sigma, dtype=torch.float32)
    xd = torch.tensor((x_dev - mu) / sigma, dtype=torch.float32)
    xe = torch.tensor((x_eval - mu) / sigma, dtype=torch.float32)
    xep = (
        torch.tensor((x_eval_para - mu) / sigma, dtype=torch.float32)
        if x_eval_para is not None
        else None
    )
    xelp = (
        torch.tensor((x_eval_llm_para - mu) / sigma, dtype=torch.float32)
        if x_eval_llm_para is not None
        else None
    )

    y_seed = torch.tensor(
        [float(_gate2_target_label(r)) for r in seed_rows],
        dtype=torch.float32,
    )
    yc_seed = torch.tensor([_constraint_targets(r) for r in seed_rows], dtype=torch.float32)

    if train_multihead:
        mlp: nn.Module = MultiHeadPrefillProbe(in_dim=xs.shape[1], hidden_dim=128)
    else:
        mlp = PrefillMLPProbe(in_dim=xs.shape[1], hidden_dim=128)

    n_pos = max(1.0, float(y_seed.sum().item()))
    n_neg = max(1.0, float((1.0 - y_seed).sum().item()))
    esc_criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([n_neg / n_pos], dtype=torch.float32))
    pos_c = torch.clamp(yc_seed.sum(dim=0), min=1.0)
    neg_c = torch.clamp(len(yc_seed) - yc_seed.sum(dim=0), min=1.0)
    con_criterion = nn.BCEWithLogitsLoss(pos_weight=neg_c / pos_c)
    opt = torch.optim.AdamW(mlp.parameters(), lr=1e-3, weight_decay=1e-2)

    mlp.train()
    for _ in range(epochs):
        opt.zero_grad()
        if train_multihead:
            esc_logits, con_logits = mlp(xs)
            loss = esc_criterion(esc_logits, y_seed) + 0.5 * con_criterion(con_logits, yc_seed)
        else:
            loss = esc_criterion(mlp(xs), y_seed)
        loss.backward()
        opt.step()

    mlp.eval()
    with torch.no_grad():
        if train_multihead:
            e_dev, c_dev = mlp(xd)
            e_eval, c_eval = mlp(xe)
            p_dev = torch.sigmoid(e_dev).numpy()
            p_eval = torch.sigmoid(e_eval).numpy()
            pc_dev = torch.sigmoid(c_dev).numpy()
            pc_eval = torch.sigmoid(c_eval).numpy()
            pc_eval_para = torch.sigmoid(mlp(xep)[1]).numpy() if xep is not None else None
            pc_eval_llm_para = torch.sigmoid(mlp(xelp)[1]).numpy() if xelp is not None else None
        else:
            p_dev = torch.sigmoid(mlp(xd)).numpy()
            p_eval = torch.sigmoid(mlp(xe)).numpy()
            pc_dev = pc_eval = pc_eval_para = pc_eval_llm_para = None

    tau_sweep: list[dict[str, float]] = []
    for tau in np.linspace(0.15, 0.85, 29):
        u_vals = []
        esc_vals = []
        for r, prob in zip(dev_rows, p_dev):
            g1 = run_gate1_lexical(r["item"]["prompt"])
            chosen = _select_mlp_run(r, float(prob), float(tau), tau_h_high)
            is_esc = int(
                not (g1.phi_prec == 1 and g1.phi_plan == 0 and g1.phi_sym == 0)
                and (g1.phi_plan == 1 or float(prob) >= float(tau))
            )
            esc_vals.append(is_esc)
            u_vals.append(float(chosen["z"]) - 0.05 * (float(chosen["T_total"]) / 250.0))
        tau_sweep.append(
            {
                "tau": float(tau),
                "utility_u005": float(np.mean(u_vals)),
                "esc_rate": float(np.mean(esc_vals)),
            }
        )
    best_row = select_cost_aware_tau(tau_sweep)
    best_tau = float(best_row["tau"])
    best_u = float(best_row["utility_u005"])

    eval_items = [r["item"] for r in eval_rows]
    eval_runs = [
        _select_mlp_run(r, float(prob), best_tau, tau_h_high)
        for r, prob in zip(eval_rows, p_eval)
    ]
    eval_tab = evaluate_system_table(eval_items, eval_runs)
    out_payload: dict[str, Any] = {
        "best_tau": best_tau,
        "dev_best_u005": best_u,
        "eval_table": {k: v for k, v in eval_tab.items() if k not in ("z_vec", "u_vec")},
    }

    if train_multihead and pc_dev is not None and pc_eval is not None:
        yc_dev = [_constraint_targets(r) for r in dev_rows]
        yc_eval = [_constraint_targets(r) for r in eval_rows]
        best_taus_c = []
        for col in (0, 1):
            y_true_d = [y[col] for y in yc_dev]
            t_best, f1_best = 0.5, -1.0
            for t in np.linspace(0.25, 0.75, 11):
                f1 = _binary_metrics(y_true_d, [int(p >= t) for p in pc_dev[:, col]])["f1"]
                if f1 > f1_best:
                    f1_best, t_best = f1, float(t)
            best_taus_c.append(t_best)

        g1_orig = [run_gate1_lexical(r["item"]["prompt"]) for r in eval_rows]
        g1_para = [run_gate1_lexical(paraphrase_ifeval_prompt(r["item"]["prompt"])) for r in eval_rows]
        out_payload["gate1_semantic_probe"] = {
            "tau_prec": best_taus_c[0],
            "tau_plan": best_taus_c[1],
            "regex_orig": {
                "prec": _binary_metrics([y[0] for y in yc_eval], [g.phi_prec for g in g1_orig]),
                "plan": _binary_metrics([y[1] for y in yc_eval], [g.phi_plan for g in g1_orig]),
            },
            "mlp_orig": {
                "prec": _binary_metrics([y[0] for y in yc_eval], [int(p >= best_taus_c[0]) for p in pc_eval[:, 0]]),
                "plan": _binary_metrics([y[1] for y in yc_eval], [int(p >= best_taus_c[1]) for p in pc_eval[:, 1]]),
            },
        }
        para_report: dict[str, Any] = {
            "regex_para": {
                "prec": _binary_metrics([y[0] for y in yc_eval], [g.phi_prec for g in g1_para]),
                "plan": _binary_metrics([y[1] for y in yc_eval], [g.phi_plan for g in g1_para]),
            }
        }
        if pc_eval_para is not None:
            para_report["mlp_para"] = {
                "prec": _binary_metrics([y[0] for y in yc_eval], [int(p >= best_taus_c[0]) for p in pc_eval_para[:, 0]]),
                "plan": _binary_metrics([y[1] for y in yc_eval], [int(p >= best_taus_c[1]) for p in pc_eval_para[:, 1]]),
            }
        out_payload["ifevalpp_paraphrase_stress"] = para_report

        if eval_llm_para_rows is not None:
            g1_llm = [run_gate1_lexical(r["item"]["prompt"]) for r in eval_llm_para_rows]
            llm_report: dict[str, Any] = {
                "regex_llm_para": {
                    "prec": _binary_metrics([y[0] for y in yc_eval], [g.phi_prec for g in g1_llm]),
                    "plan": _binary_metrics([y[1] for y in yc_eval], [g.phi_plan for g in g1_llm]),
                }
            }
            if pc_eval_llm_para is not None:
                llm_report["mlp_llm_para"] = {
                    "prec": _binary_metrics([y[0] for y in yc_eval], [int(p >= best_taus_c[0]) for p in pc_eval_llm_para[:, 0]]),
                    "plan": _binary_metrics([y[1] for y in yc_eval], [int(p >= best_taus_c[1]) for p in pc_eval_llm_para[:, 1]]),
                }
            out_payload["llm_paraphrase_stress"] = llm_report

    return out_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Optional W7: Multi-head prefill hidden-state MLP probe.")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3.5-4B")
    parser.add_argument("--out-dir", type=str, default="outputs")
    parser.add_argument("--layer", type=int, default=-1, help="-1 uses mid-layer L//2")
    parser.add_argument("--no-cache", action="store_true", help="Disable .npz disk caching of prefill hidden states")
    parser.add_argument(
        "--check-cached",
        action="store_true",
        help="Exit 0 immediately if prefill hidden-state .npz cache covers all splits, else exit 1.",
    )
    parser.add_argument(
        "--llm-paraphrase",
        action="store_true",
        help="Also evaluate Gate-1 regex vs frozen L/2 prefill MLP on natural LLM-paraphrased eval_450 prompts.",
    )
    parser.add_argument(
        "--llm-paraphrase-model",
        type=str,
        default="Qwen/Qwen3.5-9B",
        help="Frozen model used to generate natural semantic paraphrases when cache is missing.",
    )
    parser.add_argument(
        "--llm-paraphrase-cache",
        type=str,
        default="",
        help="Shared JSONL cache path for LLM-paraphrased eval_450 (defaults to <out-dir>/llm_paraphrased_ifeval_450.jsonl).",
    )
    parser.add_argument("--mock", action="store_true", help="Use deterministic synthetic embeddings")
    parser.add_argument("--shards", type=str, default="auto", help="Parallel GPU shards ('auto' or int)")
    parser.add_argument("--workers-per-gpu", type=str, default="auto", help="Workers per GPU ('auto', 'max', or int)")
    parser.add_argument("--gpu-ids", type=str, default="", help="Optional comma-separated candidate GPU IDs")
    parser.add_argument("--extract-worker-in", type=str, default="", help="Internal sharded prompt JSON input")
    parser.add_argument("--extract-worker-out", type=str, default="", help="Internal sharded .npy output")
    args = parser.parse_args()

    if args.extract_worker_in and args.extract_worker_out:
        prompts_in = json.loads(pathlib.Path(args.extract_worker_in).read_text(encoding="utf-8"))
        layer_arg = None if args.layer < 0 else args.layer
        vecs = _extract_hf_prefill_features(args.model, [], layer_idx=layer_arg, prompt_override=prompts_in)
        np.save(args.extract_worker_out, vecs)
        return

    tag = args.model.replace("/", "__")
    model_dir = pathlib.Path(args.out_dir) / tag
    seed_p = model_dir / "seed_60_cache.jsonl"
    dev_p = model_dir / "dev_60_cache.jsonl"
    eval_p = model_dir / "eval_450_cache.jsonl"
    if args.check_cached:
        if args.no_cache or not (seed_p.is_file() and dev_p.is_file() and eval_p.is_file()):
            sys.exit(1)
        s_r, d_r, e_r = _load_jsonl(seed_p), _load_jsonl(dev_p), _load_jsonl(eval_p)
        c_path = (
            model_dir / "prefill_hidden_mock.npz"
            if args.mock
            else model_dir / f"prefill_hidden_L{args.layer}.npz"
        )
        exp_keys = _expected_feature_keys({"seed": s_r, "dev": d_r, "eval": e_r, "eval_para": e_r})
        ok = _cache_covers_keys(c_path, exp_keys)
        if ok and args.llm_paraphrase:
            lp_npz = c_path.with_name(c_path.stem + "_llmpara.npz")
            ok = _cache_covers_keys(lp_npz, _expected_feature_keys({"eval_llm_para": e_r}))
        sys.exit(0 if ok else 1)

    seed_rows = _load_jsonl(seed_p)
    dev_rows = _load_jsonl(dev_p)
    eval_rows = _load_jsonl(eval_p)
    for r in seed_rows + dev_rows + eval_rows:
        _regrade_cached_gsm8k_row(r)
    eval_para_rows = [
        {"item": {**r["item"], "prompt": paraphrase_ifeval_prompt(r["item"]["prompt"])}}
        for r in eval_rows
    ]
    eval_llm_para_rows: list[dict[str, Any]] | None = None
    llm_para_meta: dict[str, Any] | None = None
    if args.llm_paraphrase:
        lp_cache = (
            pathlib.Path(args.llm_paraphrase_cache)
            if args.llm_paraphrase_cache.strip()
            else (pathlib.Path(args.out_dir) / "llm_paraphrased_ifeval_450.jsonl")
        )
        eval_llm_para_rows, llm_para_meta = generate_or_load_llm_paraphrases(
            eval_rows,
            lp_cache,
            paraphraser_model=args.llm_paraphrase_model,
            mock=bool(args.mock),
        )

    summary_path = model_dir / "matrix_summary.json"
    tau_h_high = 0.85
    if summary_path.exists():
        tau_h_high = float(
            json.loads(summary_path.read_text(encoding="utf-8"))["calibrated_params"]["tau_h_high"]
        )

    rows_by_split = {
        "seed": seed_rows,
        "dev": dev_rows,
        "eval": eval_rows,
        "eval_para": eval_para_rows,
    }
    print(
        f"[prefill_mlp] Model={args.model} | rows: seed={len(seed_rows)} "
        f"dev={len(dev_rows)} eval={len(eval_rows)} | cache={not args.no_cache} | llm_para={bool(args.llm_paraphrase)}",
        flush=True,
    )
    if args.mock:
        cache_path = model_dir / "prefill_hidden_mock.npz"

        def _mock_extract(splits: dict[str, list[dict[str, Any]]]) -> dict[str, np.ndarray]:
            return {
                "seed": _mock_prefill_features(splits["seed"]),
                "dev": _mock_prefill_features(splits["dev"]),
                "eval": _mock_prefill_features(splits["eval"]),
                "eval_para": _mock_prefill_features(splits["eval_para"], semantic_rows=splits["eval"]),
            }

        feats = _load_or_extract_cached_features(
            cache_path, rows_by_split, _mock_extract, use_cache=not args.no_cache
        )
        x_llm_para: np.ndarray | None = None
        if eval_llm_para_rows is not None:
            lp_npz = cache_path.with_name(cache_path.stem + "_llmpara.npz")
            lp_feats = _load_or_extract_cached_features(
                lp_npz,
                {"eval_llm_para": eval_llm_para_rows},
                lambda sp: {"eval_llm_para": _mock_prefill_features(sp["eval_llm_para"], semantic_rows=eval_rows)},
                use_cache=not args.no_cache,
            )
            x_llm_para = lp_feats["eval_llm_para"]
    else:
        layer_arg = None if args.layer < 0 else args.layer
        layer_tag = f"L{args.layer}"
        cache_path = model_dir / f"prefill_hidden_{layer_tag}.npz"

        def _hf_extract(splits: dict[str, list[dict[str, Any]]]) -> dict[str, np.ndarray]:
            combined = splits["seed"] + splits["dev"] + splits["eval"] + splits["eval_para"]
            all_x = _extract_hf_prefill_features_sharded(
                args.model,
                combined,
                layer_idx=layer_arg,
                shards=args.shards,
                workers_per_gpu=args.workers_per_gpu,
                gpu_ids=args.gpu_ids,
            )
            n1 = len(splits["seed"])
            n2 = n1 + len(splits["dev"])
            n3 = n2 + len(splits["eval"])
            return {
                "seed": all_x[:n1],
                "dev": all_x[n1:n2],
                "eval": all_x[n2:n3],
                "eval_para": all_x[n3:],
            }

        feats = _load_or_extract_cached_features(
            cache_path, rows_by_split, _hf_extract, use_cache=not args.no_cache
        )
        x_llm_para = None
        if eval_llm_para_rows is not None:
            lp_npz = cache_path.with_name(cache_path.stem + "_llmpara.npz")
            lp_feats = _load_or_extract_cached_features(
                lp_npz,
                {"eval_llm_para": eval_llm_para_rows},
                lambda sp: {
                    "eval_llm_para": _extract_hf_prefill_features_sharded(
                        args.model,
                        sp["eval_llm_para"],
                        layer_idx=layer_arg,
                        shards=args.shards,
                        workers_per_gpu=args.workers_per_gpu,
                        gpu_ids=args.gpu_ids,
                    )
                },
                use_cache=not args.no_cache,
            )
            x_llm_para = lp_feats["eval_llm_para"]

    res = train_and_evaluate_prefill_mlp(
        seed_rows,
        dev_rows,
        eval_rows,
        feats["seed"],
        feats["dev"],
        feats["eval"],
        tau_h_high=tau_h_high,
        x_eval_para=feats["eval_para"],
        x_eval_llm_para=x_llm_para,
        eval_llm_para_rows=eval_llm_para_rows,
        train_multihead=True,
    )
    if llm_para_meta is not None and "llm_paraphrase_stress" in res:
        res["llm_paraphrase_stress"]["meta"] = llm_para_meta
    res["model"] = args.model
    res["mode"] = "mock" if args.mock else f"layer_{args.layer}"
    res["feature_cache_path"] = str(cache_path) if not args.no_cache else None
    out_path = model_dir / "prefill_mlp_summary.json"
    out_path.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"Saved Prefill MLP probe evaluation to {out_path}")


if __name__ == "__main__":
    main()
