"""Optional Workstream W7: Gated DeltaNet State Blending on E_hurt (Qwen3.5 Hybrid Layers)."""
from __future__ import annotations

import argparse
import codecs
import copy
from datetime import datetime, timezone
import inspect
import json
import os
import pathlib
import queue
import re
import subprocess
import sys
import threading
import time
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.gpu_pool import (
    _estimate_model_billions,
    prewarm_hf_model_weights,
    select_worker_gpu_slots,
)
from scripts.run_matrix import resolve_device_and_dtype
from src.engine import (
    ensure_qwen35_device_safe_kernels,
    is_qwen4_model,
    load_hf_tokenizer_and_model,
    resolve_model_input_device,
)
from src.graders import grade_item
from src.logfmt import colorize_log_line, gpu_color, hl
from src.metrics import wilson_ci


def _load_jsonl(path: pathlib.Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _is_state_initialized(layer: Any, flag_attr: str, buf_attr: str, state_idx: int = 0) -> bool:
    buf = getattr(layer, buf_attr, None)
    flags = getattr(layer, flag_attr, None)
    if buf is None or flags is None:
        return False
    if isinstance(flags, (list, tuple)):
        if state_idx >= len(flags) or not flags[state_idx]:
            return False
    elif not flags.get(state_idx, False):
        return False
    if isinstance(buf, (list, tuple)):
        return state_idx < len(buf) and buf[state_idx] is not None
    return buf.get(state_idx, None) is not None


def _state_indices(layer: Any, flag_attr: str, buf_attr: str) -> list[int]:
    buf = getattr(layer, buf_attr, None)
    if isinstance(buf, dict):
        idxs = sorted(int(k) for k in buf.keys())
    elif isinstance(buf, (list, tuple)):
        idxs = list(range(len(buf)))
    else:
        return []
    return [i for i in idxs if _is_state_initialized(layer, flag_attr, buf_attr, state_idx=i)]


def restore_memory_states(
    cache_think: Any,
    cache_prompt: Any,
    alpha: float,
    blend_conv: bool = False,
    evict_think_kv: bool = False,
) -> dict[str, int]:
    """Interpolates DeltaNet/PLE recurrent/conv states and optionally evicts <think> from GQA/QSA KV & indexer caches."""
    n_blended_rec = 0
    n_blended_conv = 0
    n_evicted_kv = 0
    n_evicted_indexer = 0
    layers_t = getattr(cache_think, "layers", [])
    layers_p = getattr(cache_prompt, "layers", [])
    for idx in range(min(len(layers_t), len(layers_p))):
        lt = layers_t[idx]
        lp = layers_p[idx]
        if _is_state_initialized(lt, "is_recurrent_states_initialized", "recurrent_states", 0) and (
            _is_state_initialized(lp, "is_recurrent_states_initialized", "recurrent_states", 0)
        ):
            s_t = lt.recurrent_states[0]
            s_p = lp.recurrent_states[0]
            if s_t.shape == s_p.shape:
                s_p_dev = s_p.to(s_t.device)
                blended = ((1.0 - alpha) * s_t.float() + alpha * s_p_dev.float()).to(s_t.dtype)
                s_t.copy_(blended)
                n_blended_rec += 1
        # Iterate all conv_states slots: slot 0 = DeltaNet 1D conv (float),
        # Qwen4 PLE slot 1 = dilated depthwise conv (float), slot 2 = n-gram token-ID history (int64, never float-blended).
        for s_idx in _state_indices(lt, "is_conv_states_initialized", "conv_states"):
            if not _is_state_initialized(lp, "is_conv_states_initialized", "conv_states", s_idx):
                continue
            c_t = lt.conv_states[s_idx]
            c_p = lp.conv_states[s_idx]
            if c_t.shape != c_p.shape:
                continue
            if c_t.is_floating_point():
                if blend_conv:
                    c_p_dev = c_p.to(c_t.device)
                    blended_c = ((1.0 - alpha) * c_t.float() + alpha * c_p_dev.float()).to(c_t.dtype)
                    c_t.copy_(blended_c)
                    n_blended_conv += 1
            elif evict_think_kv:
                # Integer token-ID history (Qwen4 PLE conv_states[2]): align to clean prompt end on eviction.
                c_t.copy_(c_p.to(c_t.device))
        if (
            evict_think_kv
            and getattr(lt, "keys", None) is not None
            and getattr(lp, "keys", None) is not None
            and getattr(lt, "values", None) is not None
            and getattr(lp, "values", None) is not None
        ):
            lt.keys = lp.keys.to(lt.keys.device).clone()
            lt.values = lp.values.to(lt.values.device).clone()
            n_evicted_kv += 1
            # Qwen4 QSA DynamicIndexedLayer: keep indexer_keys length synchronized with evicted KV cache.
            if (
                getattr(lt, "is_indexer_initialized", False)
                and getattr(lp, "indexer_keys", None) is not None
            ):
                idx_dev = (
                    lt.indexer_keys.device
                    if getattr(lt, "indexer_keys", None) is not None
                    else lt.keys.device
                )
                lt.indexer_keys = lp.indexer_keys.to(idx_dev).clone()
                lt.is_indexer_initialized = True
                n_evicted_indexer += 1
    # Qwen4ExpTextModel caches full 3D position_ids on DynamicCache for QSA indexer RoPE; restore on eviction.
    if evict_think_kv and getattr(cache_prompt, "position_ids", None) is not None:
        pos_dev = (
            cache_think.position_ids.device
            if getattr(cache_think, "position_ids", None) is not None
            else cache_prompt.position_ids.device
        )
        cache_think.position_ids = cache_prompt.position_ids.to(pos_dev).clone()
    out_stats = {
        "n_blended_layers": n_blended_rec,
        "n_blended_conv": n_blended_conv,
        "n_evicted_kv": n_evicted_kv,
    }
    if n_evicted_indexer > 0:
        out_stats["n_evicted_indexer"] = n_evicted_indexer
    return out_stats


def blend_deltanet_states(
    cache_think: Any, cache_prompt: Any, alpha: float
) -> tuple[Any, int]:
    """Interpolates Gated DeltaNet recurrent_states: (1 - alpha) * S_think + alpha * S_prompt.

    Leaves softmax GQA key/value caches untouched. Returns (cache_think, n_blended_layers).
    """
    stats = restore_memory_states(cache_think, cache_prompt, alpha=alpha)
    return cache_think, stats["n_blended_layers"]


def _supports_logits_to_keep(model: Any) -> bool:
    """Returns True when model.forward accepts logits_to_keep to skip full-vocab prefill logits."""
    try:
        return "logits_to_keep" in inspect.signature(model.forward).parameters
    except Exception:
        return False


def is_hybrid_recurrent_model(model_id: str) -> bool:
    """Returns True for hybrid linear-attention / SSM backbones (Qwen4, Qwen3.5 Gated DeltaNet, Nemotron-H Mamba-2, etc.)."""
    low = str(model_id or "").lower()
    return any(
        tok in low
        for tok in (
            "qwen4",
            "qwen-4",
            "qwen_4",
            "qwen3.5",
            "qwen3_5",
            "deltanet",
            "nemotron",
            "mamba",
            "granite-4.0-h",
            "falcon-h1",
        )
    )


def _format_dual_mode_prefixes(
    tok: Any, prompt_str: str, model_id: str = "", freeze_smollm3_date: str = "01 November 2026"
) -> tuple[str, str]:
    """Builds (prompt_no_think, think_prefix) cleanly across Qwen4, Qwen3.5, Qwen3, SmolLM3, and Nemotron-H."""
    low = str(model_id or "").lower()
    is_smol = "smollm3" in low
    is_nem = "nemotron" in low
    is_q4 = is_qwen4_model(model_id)
    use_sys = is_smol or is_nem

    def _render(en: bool) -> str:
        msgs: list[dict[str, str]] = []
        if use_sys:
            msgs.append({"role": "system", "content": "/think" if en else "/no_think"})
        msgs.append({"role": "user", "content": prompt_str})
        attempts: list[dict[str, Any]] = []
        if is_q4 and not en:
            attempts.append({"enable_thinking": False, "reasoning_effort": "off"})
            attempts.append({"reasoning_effort": "off"})
        attempts.append({"enable_thinking": en})
        attempts.append({})
        txt = ""
        for kw in attempts:
            try:
                txt = tok.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True, **kw
                )
                break
            except (TypeError, ValueError):
                continue
        if is_smol and freeze_smollm3_date:
            txt = re.sub(r"Today Date: [^\n]+", f"Today Date: {freeze_smollm3_date}", txt)
        if en and not txt.rstrip().endswith("<think>"):
            txt += "<think>\n"
        elif not en and is_nem and txt.rstrip().endswith("<think>"):
            txt = txt.rstrip() + "\n</think>\n"
        return txt

    return _render(False), _render(True)


def generate_with_blended_deltanet(
    model: Any,
    tok: Any,
    eos_ids: set[int],
    prompt_str: str,
    t_think: str,
    alpha: float,
    max_ans_tokens: int = 1024,
    blend_conv: bool = False,
    evict_think_kv: bool = False,
    model_id: str = "",
) -> dict[str, Any]:
    """Prefills prompt + t_think, blends DeltaNet/Mamba-2 recurrent/conv states and optionally evicts <think> KV, then decodes."""
    t_start = time.perf_counter()
    inferred_id = model_id or str(getattr(getattr(model, "config", None), "_name_or_path", "") or "")
    prompt_no_think, think_prefix = _format_dual_mode_prefixes(tok, prompt_str, model_id=inferred_id)
    post_close_ws = "\n\n" if prompt_no_think.endswith("</think>\n\n") else "\n"
    prompt_with_think = f"{think_prefix}{t_think}\n</think>{post_close_ws}"

    device = resolve_model_input_device(model)
    if device.type != "cuda":
        ensure_qwen35_device_safe_kernels()
    ids_p = tok.encode(prompt_no_think, add_special_tokens=False)
    ids_f = tok.encode(prompt_with_think, add_special_tokens=False)
    if len(ids_f) < 2 or not ids_p:
        raise ValueError("Full think prefix unexpectedly shorter than 2 tokens")

    # Stop both parallel prefills right before the final post-</think> separator token so
    # recurrent, conv, and full-attention KV caches align at the exact </think> boundary before step 0.
    if len(ids_p) >= 2:
        inp_p = torch.tensor([ids_p[:-1]], dtype=torch.long, device=device)
        evict_start_pos = len(ids_p) - 1
        evict_last_id = ids_p[-1]
    else:
        inp_p = torch.tensor([ids_p], dtype=torch.long, device=device)
        evict_start_pos = len(ids_p)
        evict_last_id = ids_f[-1]
    inp_f_prefix = torch.tensor([ids_f[:-1]], dtype=torch.long, device=device)

    with torch.no_grad():
        fwd_extra: dict[str, Any] = {"logits_to_keep": 1} if _supports_logits_to_keep(model) else {}
        cache_cfg = (
            model.config.get_text_config()
            if hasattr(model.config, "get_text_config")
            else model.config
        )
        cache_p = DynamicCache(config=cache_cfg)
        _ = model(input_ids=inp_p, past_key_values=cache_p, use_cache=True, **fwd_extra)

        cache_t = DynamicCache(config=cache_cfg)
        _ = model(input_ids=inp_f_prefix, past_key_values=cache_t, use_cache=True, **fwd_extra)

        mem_stats = restore_memory_states(
            cache_t,
            cache_p,
            alpha=alpha,
            blend_conv=blend_conv,
            evict_think_kv=evict_think_kv,
        )
        n_blended = mem_stats["n_blended_layers"]
        # Release clean prompt cache immediately before 1024-tok decoding so both DynamicCaches never coexist in decode.
        del cache_p, inp_p, inp_f_prefix

        # When full-attention KV caches were evicted back to the clean prompt cache (length inp_p),
        # resume cache_position at evict_start_pos with evict_last_id; otherwise use ids_f[-1].
        if mem_stats["n_evicted_kv"] > 0:
            start_pos = evict_start_pos
            last_tok_id = evict_last_id
        else:
            start_pos = len(ids_f) - 1
            last_tok_id = ids_f[-1]
        last_tok = torch.tensor([[last_tok_id]], dtype=torch.long, device=device)
        pos = torch.tensor([start_pos], dtype=torch.long, device=device)
        t_dec0 = time.perf_counter()
        out = model(
            input_ids=last_tok,
            past_key_values=cache_t,
            cache_position=pos,
            use_cache=True,
        )

        generated: list[int] = []
        next_tok_id = int(torch.argmax(out.logits[:, -1, :], dim=-1).item())
        cur_pos = start_pos + 1
        past = out.past_key_values
        for _ in range(max_ans_tokens):
            generated.append(next_tok_id)
            if next_tok_id in eos_ids:
                break
            if len(generated) >= max_ans_tokens:
                break
            step_in = torch.tensor([[next_tok_id]], dtype=torch.long, device=device)
            step_pos = torch.tensor([cur_pos], dtype=torch.long, device=device)
            out = model(
                input_ids=step_in,
                past_key_values=past,
                cache_position=step_pos,
                use_cache=True,
            )
            past = out.past_key_values
            cur_pos += 1
            next_tok_id = int(torch.argmax(out.logits[:, -1, :], dim=-1).item())
        decode_ms = (time.perf_counter() - t_dec0) * 1000.0
        del cache_t, past, out

    text = tok.decode(generated, skip_special_tokens=True).strip()
    return {
        "a_final": text,
        "n_blended_layers": n_blended,
        "n_blended_conv": mem_stats["n_blended_conv"],
        "n_evicted_kv": mem_stats["n_evicted_kv"],
        "n_evicted_indexer": mem_stats.get("n_evicted_indexer", 0),
        "gen_tokens": len(generated),
        "decode_latency_ms": decode_ms,
        "total_latency_ms": (time.perf_counter() - t_start) * 1000.0,
    }


def _build_batched_surgery_cache(
    cache_think: Any,
    cache_prompt: Any,
    configs: list[dict[str, Any]],
) -> tuple[Any, dict[str, int]]:
    """Constructs a batch-size-K DynamicCache blending recurrent/conv states across K alpha configs.

    All entries in ``configs`` must share the same ``evict_think_kv`` boolean so every lane
    starts at the exact same token position with zero padding.
    """
    k_batch = len(configs)
    evict = bool(configs[0]["evict_think_kv"])
    batch_cache = copy.deepcopy(cache_think)
    layers_t = getattr(batch_cache, "layers", [])
    layers_p = getattr(cache_prompt, "layers", [])
    n_blended_rec = 0
    n_blended_conv = 0
    n_evicted_kv = 0
    n_evicted_indexer = 0

    for idx in range(len(layers_t)):
        lt = layers_t[idx]
        lp = layers_p[idx] if idx < len(layers_p) else None

        # 1. Recurrent states (DeltaNet / Mamba-2): shape [1, ...] -> [K, ...]
        if _is_state_initialized(lt, "is_recurrent_states_initialized", "recurrent_states", 0):
            s_t = lt.recurrent_states[0]
            if (
                lp is not None
                and _is_state_initialized(lp, "is_recurrent_states_initialized", "recurrent_states", 0)
                and s_t.shape == lp.recurrent_states[0].shape
            ):
                s_p_dev = lp.recurrent_states[0].to(s_t.device)
                s_t_f = s_t.float()
                s_p_f = s_p_dev.float()
                lanes = [
                    (((1.0 - float(cfg["alpha"])) * s_t_f) + (float(cfg["alpha"]) * s_p_f)).to(s_t.dtype)
                    for cfg in configs
                ]
                lt.recurrent_states[0] = torch.cat(lanes, dim=0).contiguous()
                n_blended_rec += 1
            elif k_batch > 1:
                lt.recurrent_states[0] = s_t.repeat(k_batch, *([1] * (s_t.ndim - 1))).contiguous()

        # 2. Conv / PLE states (float conv blended if blend_conv; int64 slot 2 aligned on eviction)
        for s_idx in _state_indices(lt, "is_conv_states_initialized", "conv_states"):
            c_t = lt.conv_states[s_idx]
            has_lp = (
                lp is not None
                and _is_state_initialized(lp, "is_conv_states_initialized", "conv_states", s_idx)
                and c_t.shape == lp.conv_states[s_idx].shape
            )
            if has_lp and c_t.is_floating_point():
                c_p_dev = lp.conv_states[s_idx].to(c_t.device)
                c_t_f = c_t.float()
                c_p_f = c_p_dev.float()
                lanes = []
                any_blended = False
                for cfg in configs:
                    if bool(cfg.get("blend_conv", False)):
                        a = float(cfg["alpha"])
                        lanes.append((((1.0 - a) * c_t_f) + (a * c_p_f)).to(c_t.dtype))
                        any_blended = True
                    else:
                        lanes.append(c_t.clone())
                lt.conv_states[s_idx] = torch.cat(lanes, dim=0).contiguous()
                if any_blended:
                    n_blended_conv += 1
            elif has_lp and evict and not c_t.is_floating_point():
                c_src = lp.conv_states[s_idx].to(c_t.device)
                lt.conv_states[s_idx] = c_src.repeat(k_batch, *([1] * (c_src.ndim - 1))).contiguous()
            elif k_batch > 1:
                lt.conv_states[s_idx] = c_t.repeat(k_batch, *([1] * (c_t.ndim - 1))).contiguous()

        # 3. Full-attention KV & QSA indexer caches
        if getattr(lt, "keys", None) is not None and getattr(lt, "values", None) is not None:
            if (
                evict
                and lp is not None
                and getattr(lp, "keys", None) is not None
                and getattr(lp, "values", None) is not None
            ):
                src_k = lp.keys.to(lt.keys.device)
                src_v = lp.values.to(lt.values.device)
                n_evicted_kv += 1
            else:
                src_k = lt.keys
                src_v = lt.values
            lt.keys = src_k.repeat(k_batch, *([1] * (src_k.ndim - 1))).contiguous()
            lt.values = src_v.repeat(k_batch, *([1] * (src_v.ndim - 1))).contiguous()

            if getattr(lt, "is_indexer_initialized", False) and getattr(lt, "indexer_keys", None) is not None:
                if evict and lp is not None and getattr(lp, "indexer_keys", None) is not None:
                    src_idx = lp.indexer_keys.to(lt.indexer_keys.device)
                    n_evicted_indexer += 1
                else:
                    src_idx = lt.indexer_keys
                lt.indexer_keys = src_idx.repeat(k_batch, *([1] * (src_idx.ndim - 1))).contiguous()
                lt.is_indexer_initialized = True

    # 4. Qwen4 3D RoPE position_ids on DynamicCache
    if getattr(batch_cache, "position_ids", None) is not None:
        pos_dev = batch_cache.position_ids.device
        if evict and getattr(cache_prompt, "position_ids", None) is not None:
            src_pos = cache_prompt.position_ids.to(pos_dev)
        else:
            src_pos = batch_cache.position_ids
        if src_pos.ndim == 3 and src_pos.shape[1] == 1:
            batch_cache.position_ids = src_pos.repeat(1, k_batch, 1).contiguous()
        elif src_pos.shape[0] == 1:
            batch_cache.position_ids = src_pos.repeat(k_batch, *([1] * (src_pos.ndim - 1))).contiguous()

    return batch_cache, {
        "n_blended_layers": n_blended_rec,
        "n_blended_conv": n_blended_conv,
        "n_evicted_kv": n_evicted_kv,
        "n_evicted_indexer": n_evicted_indexer,
    }


def _decode_batched_surgery_chunk(
    model: Any,
    tok: Any,
    eos_ids: set[int],
    device: torch.device,
    cache_think: Any,
    cache_prompt: Any,
    chunk_cfgs: list[dict[str, Any]],
    *,
    start_pos: int,
    last_tok_id: int,
    max_ans_tokens: int,
    fwd_extra: dict[str, Any],
) -> list[dict[str, Any]]:
    """Decodes K alpha configs in lockstep with zero padding from a shared prefill."""
    k_batch = len(chunk_cfgs)
    t_chunk0 = time.perf_counter()
    batch_cache, mem_stats = _build_batched_surgery_cache(cache_think, cache_prompt, chunk_cfgs)
    pad_id = (
        int(tok.pad_token_id)
        if getattr(tok, "pad_token_id", None) is not None
        else next(iter(eos_ids), 0)
    )
    last_tok = torch.full((k_batch, 1), int(last_tok_id), dtype=torch.long, device=device)
    pos = torch.tensor([int(start_pos)], dtype=torch.long, device=device)
    t_dec0 = time.perf_counter()
    out = model(
        input_ids=last_tok,
        past_key_values=batch_cache,
        cache_position=pos,
        use_cache=True,
        **fwd_extra,
    )
    next_ids = torch.argmax(out.logits[:, -1, :], dim=-1).tolist()
    generated: list[list[int]] = [[] for _ in range(k_batch)]
    finished = [False] * k_batch
    cur_pos = int(start_pos) + 1
    past = out.past_key_values

    for step_idx in range(max_ans_tokens):
        for lane in range(k_batch):
            if not finished[lane]:
                tid = int(next_ids[lane])
                generated[lane].append(tid)
                if tid in eos_ids:
                    finished[lane] = True
        if all(finished) or step_idx + 1 >= max_ans_tokens:
            break
        step_vals = [pad_id if finished[lane] else int(next_ids[lane]) for lane in range(k_batch)]
        step_in = torch.tensor(step_vals, dtype=torch.long, device=device).unsqueeze(1)
        step_pos = torch.tensor([cur_pos], dtype=torch.long, device=device)
        out = model(
            input_ids=step_in,
            past_key_values=past,
            cache_position=step_pos,
            use_cache=True,
            **fwd_extra,
        )
        past = out.past_key_values
        cur_pos += 1
        next_ids = torch.argmax(out.logits[:, -1, :], dim=-1).tolist()

    decode_ms = (time.perf_counter() - t_dec0) * 1000.0
    total_ms = (time.perf_counter() - t_chunk0) * 1000.0
    del batch_cache, past, out

    results: list[dict[str, Any]] = []
    for lane, cfg in enumerate(chunk_cfgs):
        text = tok.decode(generated[lane], skip_special_tokens=True).strip()
        results.append(
            {
                "a_final": text,
                "n_blended_layers": mem_stats["n_blended_layers"],
                "n_blended_conv": mem_stats["n_blended_conv"] if bool(cfg.get("blend_conv", False)) else 0,
                "n_evicted_kv": mem_stats["n_evicted_kv"],
                "n_evicted_indexer": mem_stats["n_evicted_indexer"],
                "gen_tokens": len(generated[lane]),
                "decode_latency_ms": decode_ms / max(1, k_batch),
                "total_latency_ms": total_ms / max(1, k_batch),
            }
        )
    return results


def generate_with_blended_deltanet_multi_alpha(
    model: Any,
    tok: Any,
    eos_ids: set[int],
    prompt_str: str,
    t_think: str,
    configs: list[dict[str, Any]],
    max_ans_tokens: int = 1024,
    model_id: str = "",
    max_alpha_batch: int = 5,
) -> list[dict[str, Any]]:
    """Shared-prefill batched state surgery across multiple (alpha, blend_conv, evict_think_kv) configs.

    Prefills ``prompt_no_think`` and ``prompt_with_think`` ONCE per item (saving 80-90% of prefills
    on 5-alpha / 10-config sweeps) and decodes same-KV-length configs in lockstep with zero padding,
    auto-falling back to K=1 (still reusing the shared prefill) on OOM or kernel batch incompatibility.
    """
    if not configs:
        return []
    if len(configs) == 1:
        cfg0 = configs[0]
        return [
            generate_with_blended_deltanet(
                model,
                tok,
                eos_ids,
                prompt_str,
                t_think,
                alpha=float(cfg0["alpha"]),
                max_ans_tokens=max_ans_tokens,
                blend_conv=bool(cfg0.get("blend_conv", False)),
                evict_think_kv=bool(cfg0.get("evict_think_kv", False)),
                model_id=model_id,
            )
        ]

    t_pref0 = time.perf_counter()
    inferred_id = model_id or str(getattr(getattr(model, "config", None), "_name_or_path", "") or "")
    prompt_no_think, think_prefix = _format_dual_mode_prefixes(tok, prompt_str, model_id=inferred_id)
    post_close_ws = "\n\n" if prompt_no_think.endswith("</think>\n\n") else "\n"
    prompt_with_think = f"{think_prefix}{t_think}\n</think>{post_close_ws}"

    device = resolve_model_input_device(model)
    if device.type != "cuda":
        ensure_qwen35_device_safe_kernels()
    ids_p = tok.encode(prompt_no_think, add_special_tokens=False)
    ids_f = tok.encode(prompt_with_think, add_special_tokens=False)
    if len(ids_f) < 2 or not ids_p:
        raise ValueError("Full think prefix unexpectedly shorter than 2 tokens")

    if len(ids_p) >= 2:
        inp_p = torch.tensor([ids_p[:-1]], dtype=torch.long, device=device)
        evict_start_pos = len(ids_p) - 1
        evict_last_id = ids_p[-1]
    else:
        inp_p = torch.tensor([ids_p], dtype=torch.long, device=device)
        evict_start_pos = len(ids_p)
        evict_last_id = ids_f[-1]
    inp_f_prefix = torch.tensor([ids_f[:-1]], dtype=torch.long, device=device)

    out_ordered: list[dict[str, Any] | None] = [None] * len(configs)
    with torch.inference_mode():
        fwd_extra: dict[str, Any] = {"logits_to_keep": 1} if _supports_logits_to_keep(model) else {}
        cache_cfg = (
            model.config.get_text_config()
            if hasattr(model.config, "get_text_config")
            else model.config
        )
        cache_p = DynamicCache(config=cache_cfg)
        _ = model(input_ids=inp_p, past_key_values=cache_p, use_cache=True, **fwd_extra)

        cache_t = DynamicCache(config=cache_cfg)
        _ = model(input_ids=inp_f_prefix, past_key_values=cache_t, use_cache=True, **fwd_extra)
        del inp_p, inp_f_prefix
        prefill_ms = (time.perf_counter() - t_pref0) * 1000.0

        # Partition by evict_think_kv so every batched lane shares identical start_pos & KV length
        partitions: dict[bool, list[tuple[int, dict[str, Any]]]] = {False: [], True: []}
        for orig_idx, cfg in enumerate(configs):
            partitions[bool(cfg.get("evict_think_kv", False))].append((orig_idx, cfg))

        step_bs = max(1, int(max_alpha_batch))
        for evict_flag, indexed_cfgs in partitions.items():
            if not indexed_cfgs:
                continue
            start_pos = evict_start_pos if evict_flag else (len(ids_f) - 1)
            last_tok_id = evict_last_id if evict_flag else ids_f[-1]
            for start in range(0, len(indexed_cfgs), step_bs):
                sub = indexed_cfgs[start : start + step_bs]
                sub_cfgs = [c for _, c in sub]
                try:
                    sub_res = _decode_batched_surgery_chunk(
                        model,
                        tok,
                        eos_ids,
                        device,
                        cache_t,
                        cache_p,
                        sub_cfgs,
                        start_pos=start_pos,
                        last_tok_id=last_tok_id,
                        max_ans_tokens=max_ans_tokens,
                        fwd_extra=fwd_extra,
                    )
                except Exception as exc:
                    if len(sub_cfgs) == 1:
                        raise
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    print(
                        f"[ext_deltanet_blend] Batched K={len(sub_cfgs)} surgery fallback to K=1 "
                        f"({type(exc).__name__}: {exc})",
                        flush=True,
                    )
                    sub_res = []
                    for single_cfg in sub_cfgs:
                        sub_res.extend(
                            _decode_batched_surgery_chunk(
                                model,
                                tok,
                                eos_ids,
                                device,
                                cache_t,
                                cache_p,
                                [single_cfg],
                                start_pos=start_pos,
                                last_tok_id=last_tok_id,
                                max_ans_tokens=max_ans_tokens,
                                fwd_extra=fwd_extra,
                            )
                        )
                for (orig_idx, _), res_item in zip(sub, sub_res):
                    res_item["total_latency_ms"] = float(res_item["total_latency_ms"]) + (
                        prefill_ms / max(1, len(configs))
                    )
                    out_ordered[orig_idx] = res_item

        del cache_p, cache_t

    return [r for r in out_ordered if r is not None]


def _snapshot_cache_tensors(cache: Any) -> dict[int, dict[str, torch.Tensor]]:
    """Clones prompt-end recurrent, conv/PLE, KV, QSA indexer, and position_ids tensors for live zero-token surgery."""
    snap: dict[int, dict[str, torch.Tensor]] = {}
    for idx, layer in enumerate(getattr(cache, "layers", [])):
        entry: dict[str, torch.Tensor] = {}
        if _is_state_initialized(layer, "is_recurrent_states_initialized", "recurrent_states", 0):
            entry["rec"] = layer.recurrent_states[0].clone()
        for s_idx in _state_indices(layer, "is_conv_states_initialized", "conv_states"):
            key = "conv" if s_idx == 0 else f"conv_{s_idx}"
            entry[key] = layer.conv_states[s_idx].clone()
        if getattr(layer, "keys", None) is not None and getattr(layer, "values", None) is not None:
            entry["keys"] = layer.keys.clone()
            entry["values"] = layer.values.clone()
            if getattr(layer, "is_indexer_initialized", False) and getattr(layer, "indexer_keys", None) is not None:
                entry["indexer_keys"] = layer.indexer_keys.clone()
        if entry:
            snap[idx] = entry
    if getattr(cache, "position_ids", None) is not None:
        snap[-1] = {"cache_position_ids": cache.position_ids.clone()}
    return snap


def _apply_snapshot_surgery(
    cache_t: Any,
    snap: dict[int, dict[str, torch.Tensor]],
    *,
    alpha: float,
    blend_conv: bool,
    evict_think_kv: bool,
) -> dict[str, int]:
    """Applies in-place state blending / <think> KV + QSA indexer + PLE eviction from a single-prefill snapshot."""
    n_rec = n_conv = n_kv = n_indexer = 0
    layers_t = getattr(cache_t, "layers", [])
    for idx, entry in snap.items():
        if idx < 0 or idx >= len(layers_t):
            continue
        lt = layers_t[idx]
        if "rec" in entry and _is_state_initialized(lt, "is_recurrent_states_initialized", "recurrent_states", 0):
            s_t = lt.recurrent_states[0]
            s_p = entry["rec"].to(s_t.device)
            if s_t.shape == s_p.shape:
                s_t.copy_(((1.0 - alpha) * s_t.float() + alpha * s_p.float()).to(s_t.dtype))
                n_rec += 1
        for k_name, c_p_raw in entry.items():
            if k_name == "conv":
                s_idx = 0
            elif k_name.startswith("conv_"):
                s_idx = int(k_name.split("_", 1)[1])
            else:
                continue
            if not _is_state_initialized(lt, "is_conv_states_initialized", "conv_states", s_idx):
                continue
            c_t = lt.conv_states[s_idx]
            c_p = c_p_raw.to(c_t.device)
            if c_t.shape != c_p.shape:
                continue
            if c_t.is_floating_point():
                if blend_conv:
                    c_t.copy_(((1.0 - alpha) * c_t.float() + alpha * c_p.float()).to(c_t.dtype))
                    n_conv += 1
            elif evict_think_kv:
                c_t.copy_(c_p)
        if evict_think_kv and "keys" in entry and "values" in entry:
            k_dev = lt.keys.device if getattr(lt, "keys", None) is not None else entry["keys"].device
            v_dev = lt.values.device if getattr(lt, "values", None) is not None else entry["values"].device
            lt.keys = entry["keys"].to(k_dev).clone()
            lt.values = entry["values"].to(v_dev).clone()
            n_kv += 1
            if "indexer_keys" in entry:
                idx_dev = (
                    lt.indexer_keys.device
                    if getattr(lt, "indexer_keys", None) is not None
                    else k_dev
                )
                lt.indexer_keys = entry["indexer_keys"].to(idx_dev).clone()
                lt.is_indexer_initialized = True
                n_indexer += 1
    if evict_think_kv and -1 in snap and "cache_position_ids" in snap[-1]:
        pos_dev = (
            cache_t.position_ids.device
            if getattr(cache_t, "position_ids", None) is not None
            else snap[-1]["cache_position_ids"].device
        )
        cache_t.position_ids = snap[-1]["cache_position_ids"].to(pos_dev).clone()
    out_stats = {
        "n_blended_layers": n_rec,
        "n_blended_conv": n_conv,
        "n_evicted_kv": n_kv,
    }
    if n_indexer > 0:
        out_stats["n_evicted_indexer"] = n_indexer
    return out_stats


def generate_end_to_end_zerotok(
    model: Any,
    tok: Any,
    eos_ids: set[int],
    prompt_str: str,
    *,
    budget_b: int = 128,
    alpha: float = 0.50,
    max_ans_tokens: int = 1024,
    blend_conv: bool = True,
    evict_think_kv: bool = False,
    model_id: str = "",
) -> dict[str, Any]:
    """True single-pass online M2-ZeroTok: pre-<think> prompt prefill -> snapshot -> Stage-1 <think> -> in-place surgery -> close </think> -> Stage-2."""
    from src.engine import P_TERM

    t_all0 = time.perf_counter()
    inferred_id = model_id or str(getattr(getattr(model, "config", None), "_name_or_path", "") or "")
    prompt_no_think, think_prefix = _format_dual_mode_prefixes(tok, prompt_str, model_id=inferred_id)
    post_close_ws = "\n\n" if prompt_no_think.endswith("</think>\n\n") else "\n"
    device = resolve_model_input_device(model)
    if device.type != "cuda":
        ensure_qwen35_device_safe_kernels()

    # Split right before "<think>" so prompt_snap captures clean pre-thinking state (never open <think> mode).
    open_idx = think_prefix.rfind("<think>")
    if open_idx > 0:
        base_prefix = think_prefix[:open_idx]
        think_open = think_prefix[open_idx:]
    else:
        base_prefix = think_prefix
        think_open = ""

    ids_base = tok.encode(base_prefix, add_special_tokens=False)
    ids_open = tok.encode(think_open, add_special_tokens=False) if think_open else []
    close_think_ids = tok.encode("</think>", add_special_tokens=False)
    pterm_ids = tok.encode(P_TERM, add_special_tokens=False)
    close_tail_ids = tok.encode(f"\n</think>{post_close_ws}", add_special_tokens=False)
    evict_close_ids = tok.encode(f"<think>\n\n</think>{post_close_ws}", add_special_tokens=False)
    post_ws_ids = tok.encode(post_close_ws, add_special_tokens=False)

    with torch.no_grad():
        fwd_extra: dict[str, Any] = {"logits_to_keep": 1} if _supports_logits_to_keep(model) else {}
        cache_cfg = (
            model.config.get_text_config()
            if hasattr(model.config, "get_text_config")
            else model.config
        )
        cache = DynamicCache(config=cache_cfg)
        inp_base = torch.tensor([ids_base], dtype=torch.long, device=device)
        out = model(input_ids=inp_base, past_key_values=cache, use_cache=True, **fwd_extra)
        prompt_snap = _snapshot_cache_tensors(out.past_key_values)
        base_len = len(ids_base)
        past = out.past_key_values
        cur_pos = base_len

        # Open Stage-1 <think> without re-prefilling the user prompt
        if ids_open:
            o_in = torch.tensor([ids_open], dtype=torch.long, device=device)
            o_pos = torch.arange(cur_pos, cur_pos + len(ids_open), dtype=torch.long, device=device)
            out = model(input_ids=o_in, past_key_values=past, cache_position=o_pos, use_cache=True, **fwd_extra)
            past = out.past_key_values
            cur_pos += len(ids_open)

        # Stage 1: Decode <think> up to budget_b tokens
        think_ids: list[int] = []
        next_tok_id = int(torch.argmax(out.logits[:, -1, :], dim=-1).item())
        closed_naturally = False
        for _ in range(max(1, int(budget_b))):
            think_ids.append(next_tok_id)
            if next_tok_id in eos_ids:
                break
            if close_think_ids and len(think_ids) >= len(close_think_ids) and think_ids[-len(close_think_ids) :] == close_think_ids:
                closed_naturally = True
                break
            if len(think_ids) >= budget_b:
                break
            step_in = torch.tensor([[next_tok_id]], dtype=torch.long, device=device)
            step_pos = torch.tensor([cur_pos], dtype=torch.long, device=device)
            out = model(input_ids=step_in, past_key_values=past, cache_position=step_pos, use_cache=True, **fwd_extra)
            past = out.past_key_values
            cur_pos += 1
            next_tok_id = int(torch.argmax(out.logits[:, -1, :], dim=-1).item())

        # Feed P_TERM if truncated (before closing </think>)
        if (not closed_naturally) and (not evict_think_kv) and pterm_ids:
            p_in = torch.tensor([pterm_ids], dtype=torch.long, device=device)
            p_pos = torch.arange(cur_pos, cur_pos + len(pterm_ids), dtype=torch.long, device=device)
            out = model(input_ids=p_in, past_key_values=past, cache_position=p_pos, use_cache=True, **fwd_extra)
            past = out.past_key_values
            cur_pos += len(pterm_ids)

        # In-place zero-token state surgery BEFORE the final </think> boundary (no Turn-2 re-prefill!)
        t_surg0 = time.perf_counter()
        mem_stats = _apply_snapshot_surgery(
            past,
            prompt_snap,
            alpha=alpha,
            blend_conv=blend_conv,
            evict_think_kv=evict_think_kv,
        )
        surgery_ms = (time.perf_counter() - t_surg0) * 1000.0
        del prompt_snap

        # Transition cleanly into post-</think> Answer Mode so neither KV nor recurrent state stays in <think>
        if mem_stats["n_evicted_kv"] > 0:
            bridge_ids = evict_close_ids or close_tail_ids or [ids_base[-1]]
            start_pos = base_len
        elif not closed_naturally:
            bridge_ids = close_tail_ids or post_ws_ids or [ids_base[-1]]
            start_pos = cur_pos
        else:
            bridge_ids = post_ws_ids or [ids_base[-1]]
            start_pos = cur_pos
        b_in = torch.tensor([bridge_ids], dtype=torch.long, device=device)
        b_pos = torch.arange(start_pos, start_pos + len(bridge_ids), dtype=torch.long, device=device)
        out = model(input_ids=b_in, past_key_values=past, cache_position=b_pos, use_cache=True, **fwd_extra)
        past = out.past_key_values
        cur_pos = start_pos + len(bridge_ids)

        # Stage 2: Decode final answer
        ans_ids: list[int] = []
        next_tok_id = int(torch.argmax(out.logits[:, -1, :], dim=-1).item())
        for _ in range(max_ans_tokens):
            ans_ids.append(next_tok_id)
            if next_tok_id in eos_ids or len(ans_ids) >= max_ans_tokens:
                break
            step_in = torch.tensor([[next_tok_id]], dtype=torch.long, device=device)
            step_pos = torch.tensor([cur_pos], dtype=torch.long, device=device)
            out = model(input_ids=step_in, past_key_values=past, cache_position=step_pos, use_cache=True, **fwd_extra)
            past = out.past_key_values
            cur_pos += 1
            next_tok_id = int(torch.argmax(out.logits[:, -1, :], dim=-1).item())
        del past, out

    total_ms = (time.perf_counter() - t_all0) * 1000.0
    t_think_txt = tok.decode(think_ids, skip_special_tokens=True).replace("</think>", "").strip()
    a_final_txt = tok.decode(ans_ids, skip_special_tokens=True).strip()
    return {
        "t_think": t_think_txt,
        "a_final": a_final_txt,
        "T_think": len(think_ids),
        "T_final": len(ans_ids),
        "T_inj": 0,
        "T_total": len(think_ids) + len(ans_ids),
        "truncated": not closed_naturally,
        "latency_ms": total_ms,
        "surgery_ms": surgery_ms,
        **mem_stats,
    }


def run_mock_blend_check(
    alphas: list[float],
    blend_conv: bool = False,
    evict_think_kv: bool = False,
) -> dict[str, Any]:
    """Exercises exact DynamicCache LinearAttentionLayer + DynamicLayer restoration on CPU."""
    try:
        from transformers.cache_utils import DynamicLayer, LinearAttentionLayer as _RecurrentLayerCls
    except ImportError:
        from transformers.cache_utils import (
            DynamicLayer,
            LinearAttentionAndFullAttentionLayer as _RecurrentLayerCls,
        )

    cache_p = DynamicCache()
    cache_t = DynamicCache()
    layer_p = _RecurrentLayerCls()
    layer_t = _RecurrentLayerCls()
    layer_p.update_recurrent_state(torch.zeros((1, 4, 8, 8)))
    layer_t.update_recurrent_state(torch.ones((1, 4, 8, 8)) * 2.0)
    layer_p.update_conv_state(torch.zeros((1, 8, 4)), state_idx=0)
    layer_t.update_conv_state(torch.ones((1, 8, 4)) * 2.0, state_idx=0)
    cache_p.layers.append(layer_p)
    cache_t.layers.append(layer_t)

    if evict_think_kv:
        kv_p = DynamicLayer()
        kv_p.update(torch.zeros((1, 2, 4, 8)), torch.zeros((1, 2, 4, 8)))
        kv_t = DynamicLayer()
        kv_t.update(torch.ones((1, 2, 9, 8)), torch.ones((1, 2, 9, 8)))
        cache_p.layers.append(kv_p)
        cache_t.layers.append(kv_t)

    results = {}
    for a in alphas:
        ct_copy = DynamicCache()
        lt_copy = _RecurrentLayerCls()
        lt_copy.update_recurrent_state(layer_t.recurrent_states[0].clone())
        lt_copy.update_conv_state(layer_t.conv_states[0].clone(), state_idx=0)
        ct_copy.layers.append(lt_copy)
        if evict_think_kv:
            kv_copy = DynamicLayer()
            kv_copy.update(cache_t.layers[1].keys.clone(), cache_t.layers[1].values.clone())
            ct_copy.layers.append(kv_copy)

        stats = restore_memory_states(
            ct_copy,
            cache_p,
            alpha=a,
            blend_conv=blend_conv,
            evict_think_kv=evict_think_kv,
        )
        mean_norm = float(ct_copy.layers[0].recurrent_states[0].mean().item())
        entry: dict[str, Any] = {
            "n_blended_layers": stats["n_blended_layers"],
            "n_blended_conv": stats["n_blended_conv"],
            "n_evicted_kv": stats["n_evicted_kv"],
            "blended_mean_val": mean_norm,
        }
        if blend_conv:
            entry["conv_mean_val"] = float(ct_copy.layers[0].conv_states[0].mean().item())
        if evict_think_kv:
            entry["evicted_kv_seq_len"] = int(ct_copy.layers[1].get_seq_length())
        results[f"alpha_{a:.2f}"] = entry
    return {
        "mode": "mock",
        "blend_conv_state": blend_conv,
        "evict_think_kv": evict_think_kv,
        "sweep": results,
    }


def _blend_key(uid: str, alpha: float, blend_conv: bool, evict_kv: bool) -> tuple[str, str, bool, bool]:
    return (str(uid), f"{float(alpha):.4f}", bool(blend_conv), bool(evict_kv))


def _load_blend_cache(path: pathlib.Path) -> dict[tuple[str, str, bool, bool], dict[str, Any]]:
    out: dict[tuple[str, str, bool, bool], dict[str, Any]] = {}
    if not path.is_file():
        return out
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        k = _blend_key(
            rec["uid"],
            float(rec["alpha"]),
            bool(rec.get("blend_conv_state", False)),
            bool(rec.get("evict_think_kv", False)),
        )
        out[k] = rec
    return out


def _filter_uncached_ehurt(
    e_hurt: list[dict[str, Any]],
    cache_map: dict[tuple[str, str, bool, bool], dict[str, Any]],
    alphas: list[float],
    blend_conv: bool,
    evict_kv: bool,
) -> list[dict[str, Any]]:
    """Returns E_hurt items missing at least one (uid, alpha, blend_conv, evict_kv) entry."""
    return [
        row
        for row in e_hurt
        if any(
            _blend_key(str(row["item"]["uid"]), a, blend_conv, evict_kv) not in cache_map
            for a in alphas
        )
    ]


_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
_BLEND_ECHO_RE = re.compile(
    r"\[deltanet_blend|completed\s+\d+/\d+|exiting cleanly|Traceback\s*\(|"
    r"OutOfMemoryError|CUDA out of memory|RuntimeError:|ValueError:|FileNotFoundError:|"
    r"\[ERROR\]|\[WARN\]|FAILED",
    re.IGNORECASE,
)


def _stream_blend_worker_output(
    s_idx: int,
    proc: subprocess.Popen[Any],
    log_path: pathlib.Path,
    event_q: queue.Queue[tuple[int, str]],
) -> None:
    """Writes worker stdout/stderr cleanly to log_path and forwards milestone/error lines."""
    stream = proc.stdout
    if stream is None:
        return
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    cur_line = ""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    is_binary = not hasattr(stream, "encoding")
    fd = None
    try:
        fd = stream.fileno() if is_binary else None
    except Exception:
        fd = None

    with log_path.open("a", encoding="utf-8", buffering=1) as log_fh:
        while True:
            try:
                if fd is not None:
                    chunk = os.read(fd, 4096)
                    if not chunk:
                        cur_line += decoder.decode(b"", final=True)
                        break
                    txt = decoder.decode(chunk, final=False)
                else:
                    raw_s = stream.read(4096)
                    if not raw_s:
                        break
                    txt = raw_s if isinstance(raw_s, str) else raw_s.decode("utf-8", errors="replace")
            except OSError:
                break
            if not txt:
                continue
            cur_line += txt
            while "\n" in cur_line:
                raw_seg, cur_line = cur_line.split("\n", 1)
                collapsed = raw_seg.rstrip("\r").split("\r")[-1]
                clean = _ANSI_ESCAPE_RE.sub("", collapsed).rstrip()
                if clean:
                    log_fh.write(clean + "\n")
                    if _BLEND_ECHO_RE.search(clean):
                        event_q.put((s_idx, clean))
        if cur_line:
            collapsed = cur_line.rstrip("\r").split("\r")[-1]
            clean = _ANSI_ESCAPE_RE.sub("", collapsed).rstrip()
            if clean:
                log_fh.write(clean + "\n")
                if _BLEND_ECHO_RE.search(clean):
                    event_q.put((s_idx, clean))
    try:
        stream.close()
    except OSError:
        pass


def _tail_log_lines(path: pathlib.Path, max_lines: int = 25) -> list[str]:
    if not path.is_file():
        return []
    try:
        return path.read_text(encoding="utf-8", errors="replace").splitlines()[-max_lines:]
    except OSError:
        return []


def _terminate_procs(procs: list[tuple[int, subprocess.Popen[Any]]]) -> None:
    """Gracefully terminates active worker subprocesses so sibling partial shards can be harvested."""
    alive = [p for _, p in procs if p.poll() is None]
    if not alive:
        return
    for p in alive:
        try:
            p.terminate()
        except OSError:
            pass
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline:
        if all(p.poll() is not None for p in alive):
            return
        time.sleep(0.1)
    for p in alive:
        if p.poll() is None:
            try:
                p.kill()
            except OSError:
                pass


def _harvest_partial_blend_shards(
    blend_cache_path: pathlib.Path, shard_dir: pathlib.Path
) -> dict[tuple[str, str, bool, bool], dict[str, Any]]:
    """Merges any completed or interrupted deltanet_blend_shard_*.jsonl files into canonical cache."""
    merged = _load_blend_cache(blend_cache_path)
    if not shard_dir.is_dir():
        return merged
    shard_files = sorted(shard_dir.glob("deltanet_blend_shard_*.jsonl"))
    if not shard_files:
        return merged
    before_n = len(merged)
    for sp in shard_files:
        if sp.is_file():
            merged.update(_load_blend_cache(sp))
            sp.unlink(missing_ok=True)
    try:
        if not any(shard_dir.iterdir()):
            shard_dir.rmdir()
    except OSError:
        pass
    if len(merged) > before_n or not blend_cache_path.is_file():
        tmp_c = blend_cache_path.with_suffix(".jsonl.tmp")
        with tmp_c.open("w", encoding="utf-8") as fh:
            for rec in merged.values():
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        tmp_c.replace(blend_cache_path)
    return merged


def _detect_auto_slots(
    model_id: str, n_items: int, attempt: int = 1, gpu_ids: str = ""
) -> list[str]:
    if not torch.cuda.is_available() or n_items <= 0:
        return []
    raw_vis = (str(gpu_ids).strip() or os.environ.get("CUDA_VISIBLE_DEVICES", "").strip())
    cands = [x.strip() for x in raw_vis.split(",") if x.strip()] if raw_vis else None
    wait_sec = int(os.environ.get("CBARR_WAIT_GPU_SEC", "3600"))
    wpg = "1" if attempt >= 2 else os.environ.get("CBARR_WORKERS_PER_GPU", "auto")
    s_mult = 1.0 + 0.25 * max(0, int(attempt) - 1)
    slots = select_worker_gpu_slots(
        model_id,
        candidate_ids=cands,
        workers_per_gpu=wpg,
        max_gpus=8,
        wait_timeout_sec=wait_sec,
        stage="blend",
        safety_mult=s_mult,
    )
    return slots[:n_items]


def _summarize_and_save_blend(
    out_path: pathlib.Path,
    model_id: str,
    e_hurt: list[dict[str, Any]],
    alphas: list[float],
    blend_conv: bool,
    evict_kv: bool,
    cache_map: dict[tuple[str, str, bool, bool], dict[str, Any]],
) -> None:
    alpha_summary: dict[str, Any] = {}
    for idx_a, a in enumerate(alphas, start=1):
        all_pass, inh_pass, str_pass = [], [], []
        n_blended = 0
        n_blended_conv = 0
        n_evicted_kv = 0
        for row in e_hurt:
            uid = str(row["item"]["uid"])
            rec = cache_map[_blend_key(uid, a, blend_conv, evict_kv)]
            n_blended = max(n_blended, int(rec["n_blended_layers"]))
            n_blended_conv = max(n_blended_conv, int(rec.get("n_blended_conv", 0)))
            n_evicted_kv = max(n_evicted_kv, int(rec.get("n_evicted_kv", 0)))
            g = rec["grade"]
            all_pass.append(int(g["z"]))
            if g.get("inhibition_strict_all") is not None:
                inh_pass.append(int(g["inhibition_strict_all"]))
            if g.get("structural_strict_all") is not None:
                str_pass.append(int(g["structural_strict_all"]))

        _, lo, hi = wilson_ci(sum(all_pass), len(all_pass))
        if e_hurt and n_blended == 0 and n_evicted_kv == 0:
            print(
                f"[WARN] alpha={a:.2f}: modified 0 recurrent/KV layers (check model cache architecture).",
                flush=True,
            )
        alpha_summary[f"{a:.2f}"] = {
            "alpha": a,
            "n_ehurt": len(e_hurt),
            "n_blended_layers": n_blended,
            "n_blended_conv": n_blended_conv,
            "n_evicted_kv": n_evicted_kv,
            "overall_recovery_pct": 100.0 * float(np.mean(all_pass)) if all_pass else 0.0,
            "overall_wilson_ci95": [100.0 * lo, 100.0 * hi],
            "inhibition_recovery_pct": 100.0 * float(np.mean(inh_pass)) if inh_pass else 0.0,
            "structural_recovery_pct": 100.0 * float(np.mean(str_pass)) if str_pass else 0.0,
        }
        print(
            f"[deltanet_blend] ({idx_a}/{len(alphas)}) alpha={a:.2f}: "
            f"recovery={alpha_summary[f'{a:.2f}']['overall_recovery_pct']:.1f}% "
            f"({sum(all_pass)}/{len(e_hurt)})",
            flush=True,
        )

    payload = {
        "model": model_id,
        "n_ehurt": len(e_hurt),
        "blend_conv_state": blend_conv,
        "evict_think_kv": evict_kv,
        "alphas": alpha_summary,
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Saved DeltaNet blending results to {out_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Optional W7: Interpolate DeltaNet recurrent/conv states and evict <think> KV on E_hurt."
    )
    parser.add_argument("--model", type=str, default="Qwen/Qwen3.5-4B")
    parser.add_argument("--out-dir", type=str, default="outputs")
    parser.add_argument("--alphas", type=float, nargs="+", default=[0.0, 0.25, 0.5, 0.75, 1.0])
    parser.add_argument("--max-items", type=int, default=0, help="0 means all E_hurt items")
    parser.add_argument(
        "--blend-conv-state",
        action="store_true",
        help="Also linearly interpolate Gated DeltaNet 1D conv_states alongside recurrent_states.",
    )
    parser.add_argument(
        "--evict-think-kv",
        action="store_true",
        help="Evict <think> tokens from full-attention GQA KV caches back to the prompt KV cache.",
    )
    parser.add_argument(
        "--shards",
        type=str,
        default="auto",
        help="Number of parallel GPU workers ('auto' or positive integer).",
    )
    parser.add_argument(
        "--gpu-ids",
        type=str,
        default="",
        help="Optional comma-separated GPU IDs to constrain auto slot selection (defaults to CUDA_VISIBLE_DEVICES).",
    )
    parser.add_argument("--shard-idx", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--max-retries", type=int, default=2, help="Auto-retry partial GPU OOM failures.")
    parser.add_argument("--retry-wait-sec", type=int, default=15)
    parser.add_argument(
        "--out-json",
        type=str,
        default="",
        help="Optional summary JSON output path (defaults to <out-dir>/<model>/ext_deltanet_blend.json).",
    )
    parser.add_argument(
        "--check-cached",
        action="store_true",
        help="Exit 0 immediately if all requested (uid, alpha, blend_conv, evict_kv) entries and summary exist.",
    )
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--mock", action="store_true", help="Run CPU DynamicCache unit sweep only")
    args = parser.parse_args()

    tag = args.model.replace("/", "__")
    model_dir = pathlib.Path(args.out_dir) / tag
    model_dir.mkdir(parents=True, exist_ok=True)
    out_path = pathlib.Path(args.out_json) if str(args.out_json).strip() else (model_dir / "ext_deltanet_blend.json")
    blend_cache_path = model_dir / "ext_deltanet_blend_cache.jsonl"

    if args.check_cached:
        cache_path = model_dir / "diag_ehurt_cache.jsonl"
        if not cache_path.is_file():
            sys.exit(1)
        rows = _load_jsonl(cache_path)
        e_hurt = [
            r for r in rows if int(r["b0"]["z"]) == 1 and int(r["b1b"]["z"]) == 0 and r["b1b"]["t_think"]
        ]
        if args.max_items > 0:
            e_hurt = e_hurt[: args.max_items]
        peek_cache = _load_blend_cache(blend_cache_path)
        s_dir = model_dir / "shards"
        if s_dir.is_dir():
            for sp in sorted(s_dir.glob("deltanet_blend_shard_*.jsonl")):
                if sp.is_file():
                    peek_cache.update(_load_blend_cache(sp))
        unc = _filter_uncached_ehurt(
            e_hurt, peek_cache, args.alphas, args.blend_conv_state, args.evict_think_kv
        )
        sys.exit(0 if (not unc and (out_path.is_file() or peek_cache or not e_hurt)) else 1)

    if args.mock:
        res = run_mock_blend_check(
            args.alphas,
            blend_conv=args.blend_conv_state,
            evict_think_kv=args.evict_think_kv,
        )
        out_path.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        print(f"Saved mock DeltaNet blend check to {out_path}")
        return

    cache_path = model_dir / "diag_ehurt_cache.jsonl"
    if not cache_path.exists():
        raise FileNotFoundError(f"Run scripts/run_matrix.py first to populate {cache_path}")

    rows = _load_jsonl(cache_path)
    e_hurt = [
        r for r in rows if int(r["b0"]["z"]) == 1 and int(r["b1b"]["z"]) == 0 and r["b1b"]["t_think"]
    ]
    if args.max_items > 0:
        e_hurt = e_hurt[: args.max_items]

    shard_dir = model_dir / "shards"
    is_worker = bool(args.worker or args.num_shards > 1)
    canon_cache = (
        _load_blend_cache(blend_cache_path)
        if is_worker
        else _harvest_partial_blend_shards(blend_cache_path, shard_dir)
    )
    uncached_items = _filter_uncached_ehurt(
        e_hurt, canon_cache, args.alphas, args.blend_conv_state, args.evict_think_kv
    )
    if not is_worker and not uncached_items:
        print(
            f"[deltanet_blend] All {len(e_hurt) * len(args.alphas)} (item, alpha) pairs cached; summarizing immediately.",
            flush=True,
        )
        _summarize_and_save_blend(
            out_path,
            args.model,
            e_hurt,
            args.alphas,
            args.blend_conv_state,
            args.evict_think_kv,
            canon_cache,
        )
        return

    # Parent supervisor dispatches uncached items across live free-VRAM GPU worker subprocesses with retry.
    if not is_worker:
        has_cuda = bool(torch.cuda.is_available())
        req_multi = args.shards != "auto" and int(args.shards) > 1
        if has_cuda or req_multi:
            prewarmed = False if args.mock else prewarm_hf_model_weights(args.model)

            max_attempts = max(0, int(args.max_retries)) + 1
            merged = canon_cache
            for attempt in range(1, max_attempts + 1):
                merged = _harvest_partial_blend_shards(blend_cache_path, shard_dir)
                uncached_items = _filter_uncached_ehurt(
                    e_hurt, merged, args.alphas, args.blend_conv_state, args.evict_think_kv
                )
                if not uncached_items:
                    break
                if args.shards == "auto":
                    slot_gpus = _detect_auto_slots(
                        args.model, len(uncached_items), attempt=attempt, gpu_ids=args.gpu_ids
                    )
                else:
                    req_n = max(1, min(len(uncached_items), int(args.shards)))
                    auto_s = _detect_auto_slots(
                        args.model, req_n, attempt=attempt, gpu_ids=args.gpu_ids
                    )
                    slot_gpus = (
                        (auto_s * ((req_n // max(1, len(auto_s))) + 1))[:req_n]
                        if auto_s
                        else ([] if has_cuda else ["cpu"] * req_n)
                    )

                if not slot_gpus:
                    raise RuntimeError(
                        f"No CUDA GPU with sufficient free VRAM became available for {args.model} DeltaNet Blend."
                    )

                eff_shards = len(slot_gpus)
                log_dir = pathlib.Path(os.environ.get("CBARR_LOG_DIR") or (pathlib.Path(args.out_dir) / "logs"))
                log_dir.mkdir(parents=True, exist_ok=True)
                run_id = os.environ.get("CBARR_RUN_ID", "").strip() or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
                print(
                    f"[deltanet_blend] Attempt {attempt}/{max_attempts}: spawning {eff_shards} worker(s) on GPUs {slot_gpus} "
                    f"for {len(uncached_items)}/{len(e_hurt)} remaining items x {len(args.alphas)} alphas "
                    f"(logs: {log_dir}/deltanet_blend_{run_id}_a{attempt}_gpu{{0..{eff_shards - 1}}}_{tag}.log)...",
                    flush=True,
                )
                shard_dir.mkdir(parents=True, exist_ok=True)
                procs: list[tuple[int, subprocess.Popen[Any]]] = []
                worker_logs: dict[int, pathlib.Path] = {}
                reader_threads: list[threading.Thread] = []
                event_q: queue.Queue[tuple[int, str]] = queue.Queue()
                failed_rc = 0
                try:
                    raw_stag = os.environ.get("CBARR_SPAWN_STAGGER_SEC", "").strip()
                    if raw_stag:
                        stagger_s = max(0.0, min(15.0, float(raw_stag)))
                    else:
                        pb = _estimate_model_billions(args.model)
                        stagger_s = 8.0 if pb >= 7.0 else (3.0 if pb >= 2.8 else 1.5)
                    for s_idx in range(eff_shards):
                        if s_idx > 0 and slot_gpus[s_idx] != "cpu" and stagger_s > 0.0:
                            time.sleep(stagger_s)
                        env = os.environ.copy()
                        if slot_gpus[s_idx] != "cpu":
                            env["CUDA_VISIBLE_DEVICES"] = slot_gpus[s_idx]
                        env["PYTHONUNBUFFERED"] = "1"
                        env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
                        for tvar in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
                            env.setdefault(tvar, "4")
                        env.setdefault("TOKENIZERS_PARALLELISM", "false")
                        if prewarmed:
                            env.setdefault("HF_HUB_OFFLINE", "1")
                        w_log = log_dir / f"deltanet_blend_{run_id}_a{attempt}_gpu{s_idx}_{tag}.log"
                        worker_logs[s_idx] = w_log
                        with w_log.open("a", encoding="utf-8") as lfh:
                            lfh.write(
                                f"[blend shard {s_idx}/{eff_shards} | dev={slot_gpus[s_idx]} | model={args.model}]\n"
                            )
                        cmd = [
                            sys.executable,
                            str(pathlib.Path(__file__).resolve()),
                            "--worker",
                            "--model",
                            args.model,
                            "--out-dir",
                            args.out_dir,
                            "--alphas",
                            *[str(a) for a in args.alphas],
                            "--max-items",
                            str(args.max_items),
                            "--shard-idx",
                            str(s_idx),
                            "--num-shards",
                            str(eff_shards),
                        ]
                        if args.blend_conv_state:
                            cmd.append("--blend-conv-state")
                        if args.evict_think_kv:
                            cmd.append("--evict-think-kv")
                        proc = subprocess.Popen(
                            cmd,
                            env=env,
                            stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT,
                        )
                        procs.append((s_idx, proc))
                        if getattr(proc, "stdout", None) is not None:
                            th = threading.Thread(
                                target=_stream_blend_worker_output,
                                args=(s_idx, proc, w_log, event_q),
                                daemon=True,
                            )
                            th.start()
                            reader_threads.append(th)

                    pending = list(procs)
                    while pending:
                        while True:
                            try:
                                ev_idx, ev_line = event_q.get_nowait()
                            except queue.Empty:
                                break
                            b_tag = hl(f"[Blend GPU{ev_idx}(dev={slot_gpus[ev_idx]})]", gpu_color(ev_idx))
                            print(f"{b_tag} {colorize_log_line(ev_line)}", flush=True)
                        still_running: list[tuple[int, subprocess.Popen[Any]]] = []
                        for s_idx, p in pending:
                            rc = p.poll()
                            if rc is None:
                                still_running.append((s_idx, p))
                            elif rc != 0:
                                failed_rc = rc
                                w_log = worker_logs[s_idx]
                                print(
                                    hl(
                                        f"[deltanet_blend] Worker shard={s_idx}/{eff_shards} (dev={slot_gpus[s_idx]}) "
                                        f"failed (exit={rc}) — log: {w_log}",
                                        "red",
                                    ),
                                    flush=True,
                                )
                                _terminate_procs(
                                    [item for item in pending if item[0] != s_idx]
                                )
                                for th in reader_threads:
                                    th.join(timeout=2.0)
                                while not event_q.empty():
                                    ev_idx, ev_line = event_q.get_nowait()
                                    b_tag = hl(f"[Blend GPU{ev_idx}(dev={slot_gpus[ev_idx]})]", gpu_color(ev_idx))
                                    print(f"{b_tag} {colorize_log_line(ev_line)}", flush=True)
                                tail = _tail_log_lines(w_log, max_lines=25)
                                if tail:
                                    print(hl(f"--- Last lines of failed blend worker log ({w_log}) ---", "red"), flush=True)
                                    for ln in tail:
                                        print(f"  {hl(f'[Blend GPU{s_idx}!]', 'red')} {colorize_log_line(ln)}", flush=True)
                                    print(hl("--- End failed blend worker log ---", "red"), flush=True)
                                still_running = []
                                break
                        pending = still_running
                        if pending:
                            try:
                                ev_idx, ev_line = event_q.get(timeout=0.5)
                                b_tag = hl(f"[Blend GPU{ev_idx}(dev={slot_gpus[ev_idx]})]", gpu_color(ev_idx))
                                print(f"{b_tag} {colorize_log_line(ev_line)}", flush=True)
                            except queue.Empty:
                                pass
                    for th in reader_threads:
                        th.join(timeout=2.0)
                    while not event_q.empty():
                        ev_idx, ev_line = event_q.get_nowait()
                        b_tag = hl(f"[Blend GPU{ev_idx}(dev={slot_gpus[ev_idx]})]", gpu_color(ev_idx))
                        print(f"{b_tag} {colorize_log_line(ev_line)}", flush=True)
                finally:
                    _terminate_procs(procs)
                    for th in reader_threads:
                        th.join(timeout=1.0)
                    merged = _harvest_partial_blend_shards(blend_cache_path, shard_dir)

                if failed_rc == 0:
                    break
                if attempt < max_attempts:
                    wait_s = max(0, int(args.retry_wait_sec))
                    print(
                        f"[deltanet_blend] Retrying remaining items after {wait_s}s live GPU rescan...",
                        flush=True,
                    )
                    if wait_s > 0:
                        time.sleep(wait_s)
                else:
                    raise RuntimeError(
                        f"deltanet_blend shard worker exited with status {failed_rc} after {max_attempts} attempts"
                    )

            merged = _harvest_partial_blend_shards(blend_cache_path, shard_dir)
            _summarize_and_save_blend(
                out_path,
                args.model,
                e_hurt,
                args.alphas,
                args.blend_conv_state,
                args.evict_think_kv,
                merged,
            )
            return

    my_items = uncached_items[args.shard_idx :: args.num_shards] if is_worker else uncached_items
    worker_cache_path = (
        (model_dir / "shards" / f"deltanet_blend_shard_{args.shard_idx}_of_{args.num_shards}.jsonl")
        if is_worker
        else blend_cache_path
    )
    tag_lbl = f"shard={args.shard_idx}/{args.num_shards}" if is_worker else "single"
    if not my_items:
        print(f"[deltanet_blend {tag_lbl}] 0 uncached items assigned; exiting cleanly.", flush=True)
        return
    worker_cache_path.parent.mkdir(parents=True, exist_ok=True)
    known = dict(canon_cache)
    known.update(_load_blend_cache(worker_cache_path))

    offline = os.environ.get("HF_HUB_OFFLINE", "").lower() in ("1", "true", "yes")
    dev, dtype = resolve_device_and_dtype("auto", "auto")
    tok, model, device = load_hf_tokenizer_and_model(
        args.model,
        device=dev,
        dtype=dtype,
        local_files_only=offline,
    )

    eos_raw = tok.eos_token_id
    eos_ids = set(eos_raw if isinstance(eos_raw, list) else [eos_raw])
    gen_eos = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    if isinstance(gen_eos, int):
        eos_ids.add(gen_eos)
    elif isinstance(gen_eos, (list, tuple)):
        eos_ids.update(int(x) for x in gen_eos if x is not None)
    for special in ("<|im_end|>", "<|endoftext|>", "<|end_of_text|>", "<|eot_id|>", "<SPECIAL_12>", "</s>"):
        tid = tok.convert_tokens_to_ids(special)
        if isinstance(tid, int) and tid >= 0 and tid != tok.unk_token_id:
            eos_ids.add(int(tid))

    print(
        f"[deltanet_blend {tag_lbl}] Model={args.model} | items={len(my_items)} remaining ({len(e_hurt)} total) | "
        f"alphas={args.alphas} on device={device} ({dtype})",
        flush=True,
    )
    log_every = 5 if len(my_items) <= 25 else 10
    t0 = time.perf_counter()
    with worker_cache_path.open("a", encoding="utf-8") as fh:
        for i_row, row in enumerate(my_items, start=1):
            uid = str(row["item"]["uid"])
            for a in args.alphas:
                key = _blend_key(uid, a, args.blend_conv_state, args.evict_think_kv)
                if key in known:
                    continue
                out = generate_with_blended_deltanet(
                    model,
                    tok,
                    eos_ids,
                    row["item"]["prompt"],
                    row["b1b"]["t_think"],
                    alpha=a,
                    blend_conv=args.blend_conv_state,
                    evict_think_kv=args.evict_think_kv,
                    model_id=args.model,
                )
                g = grade_item(row["item"], out["a_final"])
                rec = {
                    "uid": uid,
                    "alpha": float(a),
                    "blend_conv_state": bool(args.blend_conv_state),
                    "evict_think_kv": bool(args.evict_think_kv),
                    "n_blended_layers": int(out["n_blended_layers"]),
                    "n_blended_conv": int(out.get("n_blended_conv", 0)),
                    "n_evicted_kv": int(out.get("n_evicted_kv", 0)),
                    "a_final": out["a_final"],
                    "grade": g,
                }
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
                known[key] = rec
            if i_row % log_every == 0 or i_row == len(my_items):
                print(
                    f"[deltanet_blend {tag_lbl}] completed {i_row}/{len(my_items)} items "
                    f"({time.perf_counter() - t0:.1f}s)",
                    flush=True,
                )

    if not is_worker:
        _summarize_and_save_blend(
            out_path,
            args.model,
            e_hurt,
            args.alphas,
            args.blend_conv_state,
            args.evict_think_kv,
            known,
        )
    del model, tok
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
