"""Template-normalized routing, fast entropy/inertia probing, and C-BARR interventions."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import functools
import gc
import hashlib
import importlib
import inspect
import math
import os
import re
import time
from typing import Any
import numpy as np
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    LogitsProcessor,
    LogitsProcessorList,
)

from src.graders import strip_special_end_tokens

# Word-form and ordinal helpers calibrated on seed_60 / dev_60 IFEval + GSM8K rules
_NUM_WORD = (
    r"(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|"
    r"eleven|twelve|fifteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|"
    r"once|twice|thrice|double|triple|half|a couple|several)"
)
_ORDINAL_WORD = (
    r"(?:\d+(?:st|nd|rd|th)|first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth)"
)

# Unit-bound numerals (e.g., "300 words", "1990s", "2nd paragraph") are masked inside formatting
# clauses before counting numbers for phi_sym so length/structural rules don't mimic math problems.
UNIT_NUM_RE = re.compile(
    r"\b\d+\s*(?:words?|sentences?|paragraphs?|sections?|bullets?|"
    r"bullet points?|items?|lines?|characters?|letters?|times?|commas?|asterisks?|placeholders?)\b"
    r"|\b(?:18|19|20)\d0s\b"
    r"|\b\d+(?:st|nd|rd|th)\s+paragraph\b",
    re.IGNORECASE,
)
_ALWAYS_MASK_NUM_RE = re.compile(
    r"\b(?:18|19|20)\d0s\b|\b\d+(?:st|nd|rd|th)\s+paragraph\b|\bsection\s+\d+\b",
    re.IGNORECASE,
)
STANDALONE_NUM_RE = re.compile(r"(?<!\w)-?\d+(?:\.\d+)?(?!\w)")
REPEAT_PROMPT_RE = re.compile(
    r"(?:repeat the (?:request|prompt)|first[, ]+repeat)", re.IGNORECASE
)

# Capital-word frequency rules belong to Precision (change_case:capital_word_frequency)
# and should not falsely trigger structural Planning rules.
CAPITAL_WORD_FREQ_RE = re.compile(
    r"(?:\bwords?\s+(?:with|in)\s+all[- ]?(?:capital letters|caps)|"
    r"\ball[- ]?(?:capital|caps)\s+words?\b)",
    re.IGNORECASE,
)
_CAP_FREQ_STRIP_RE = re.compile(
    r"(?:(?:use|include|at least|at most|less than|fewer than|more than|only|\d+|some|a few)\s+)*"
    r"(?:words?\s+(?:with|in)\s+all[- ]?(?:capital letters|caps)|all[- ]?(?:capital|caps)\s+words?)"
    r"(?:\s+(?:in your response|should appear|at least|at most|less than|fewer than|more than|only|than|times|words|\d+|,))*",
    re.IGNORECASE,
)

# Aligned across all 15 PRECISION_IDS (5 Inhibition + 10 Structural)
PRECISION_RE = re.compile(
    r"(without using|(?:do not|don't|never)\s+(?:use|include|mention|contain|say|write)|"
    r"refrain from|no commas?|forbidden|"
    r"\bjson\b|all lowercase|lowercase letters|no capital letters|"
    r"all (?:capital|uppercase)|capital letters only|"
    r"words?\s+(?:with|in)\s+all[- ]?(?:capital letters|caps)|all[- ]?(?:capital|caps)\s+words?|"
    r"(?:end|finish)\s+(?:your|the)\s+(?:entire\s+)?(?:response|answer|reply|song|letter|story|essay|poem|email|message|text)(?:\s+with)?|"
    r"exact phrase|no (?:other|additional) words should follow|very end of your (?:entire )?response|"
    r"wrap your (?:entire )?response|double quotation marks|double quotes|"
    r"answer with one of the following|constrained to|my answer is (?:yes|no|maybe)|"
    r"double angular brackets|<<[^>]*>>|"
    r"post\s*script|\bp\.\s*p?\.?\s*s\.?(?!\w)|"
    r"placeholders?|square brackets|"
    r"include (?:the )?keywords?|"
    r"entire response should be in [a-z]+|no other language is allowed|"
    r"repeat the (?:request|prompt)|first[, ]+repeat)",
    re.IGNORECASE,
)

# Aligned across all 10 PLANNING_IDS (supports digits, spelled-out numbers, ordinals, and ranges)
PLANNING_RE = re.compile(
    rf"((?:at least|less than|fewer than|more than|around|approximately|exactly|at most|\d+\+)\s*"
    rf"(?:{_NUM_WORD})(?:\s+(?:[a-z-]+)){{0,2}}\s*"
    rf"(?:words?|sentences?|paragraphs?|sections?|bullets?|bullet points?|times?)|"
    rf"(?:appear|use|used|using|repeat(?:ed)?|occur(?:s)?|mention(?:ed)?|include(?:d)?|say|write)\s+"
    rf"[^.!?\n]{{0,35}}\b(?:at least|less than|fewer than|more than|at most|exactly)\s+(?:once|twice|thrice)\b|"
    rf"(?:contain(?:s)?|have|has|include(?:s)?|write(?:\s+in)?|there should be|divide(?:d)? into|consist(?:s)? of)\s+"
    rf"(?:at least |less than |fewer than |more than |around |exactly |about )?"
    rf"(?:{_NUM_WORD})(?:\s+(?:[a-z-]+)){{0,2}}\s+"
    rf"(?:words?|sentences?|paragraphs?|sections?|bullets?|bullet points?)|"
    rf"\b(?:{_NUM_WORD}|\d+\+)\s*(?:-\s*)?(?:word|sentence|paragraph)\b|"
    rf"(?:number\s+of\s+(?:words|sentences|paragraphs|sections)[^.!?\n]{{0,40}}in\s+the\s+range\s+of\s+\d+\s+to\s+\d+|"
    rf"between\s+(?:{_NUM_WORD})\s+and\s+(?:{_NUM_WORD})\s+(?:words?|sentences?|paragraphs?|sections?))|"
    r"markdown divider|\*\s*\*\s*\*|"
    rf"(?:{_ORDINAL_WORD}\s+paragraph|paragraph\s+(?:{_NUM_WORD}))\s+must\s+start\s+with|"
    r"bullet points?|multiple sections|section\s+x|highlighted sections?|"
    rf"italicize\s+(?:at\s+least\s+)?(?:{_NUM_WORD})[^.!?\n]{{0,30}}sections?|"
    r"(?:letter|word)\s+['\"]?[a-z0-9_]+['\"]?\s+(?:should\s+appear|at\s+least|less\s+than|more\s+than)|"
    r"two (?:different )?responses|\*{6})",
    re.IGNORECASE,
)

MATH_CUE_RE = re.compile(
    r"(=|%|\$|how many|how much|how long|how old|how far|calculate|total|altogether|remaining|"
    r"average|profit|difference|per\s+(?:hour|day|week|month|year|minute|gallon|pound|item|mile|box|pack|dozen)|"
    r"each\s+(?:day|week|month|year|hour|minute|person|item|box)|"
    r"ratio|twice|thrice|triple|quadruple|half|"
    r"spent|spend|cost|costs|earned|earn|paid|save[sd]?|bought|weighs|weight|mph|km/h|"
    r"(?:years?|months?)\s+(?:old|younger|older)|times?\s+as\s+(?:many|much|long|old|fast))",
    re.IGNORECASE,
)

INERTIA_MARKERS: Sequence[str] = (
    "step", "because", "first", "let's", "therefore", "wait", "since"
)
REFLECTION_SPLIT_RE = re.compile(r"\b(?:Wait|Alternatively|Hmm)\b|\n\n")
# Deliberation-closing phrase spliced before </think> when a budget cap truncates <think>
P_TERM = "\nOkay, I think I have finished thinking."


@dataclass(frozen=True)
class Gate1Output:
    phi_sym: int
    phi_plan: int
    phi_prec: int
    anchor_clause: str


def _strip_cap_word_freq_for_plan(text: str) -> str:
    """Removes pure capital-word-frequency phrases before running PLANNING_RE."""
    if not CAPITAL_WORD_FREQ_RE.search(text):
        return text
    return _CAP_FREQ_STRIP_RE.sub(" ", text)


def _truncate_words(text: str, max_words: int) -> str:
    words = text.split()
    if len(words) <= max_words:
        return " ".join(words)
    return " ".join(words[:max_words])


def run_gate1_lexical(prompt: str) -> Gate1Output:
    """Runs Gate 1: sub-millisecond regex constraint screening and balanced anchor-clause extraction."""
    # Evaluate planning/precision first; mask structural unit counts only inside non-question constraint clauses
    # so GSM8K word problems mentioning "450 words" or "15 items" keep their numeric signals for phi_sym.
    plan_text = _strip_cap_word_freq_for_plan(prompt)
    phi_plan = int(bool(PLANNING_RE.search(plan_text)))
    phi_prec = int(bool(PRECISION_RE.search(prompt)))

    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", prompt.strip()) if s.strip()]
    masked_sents: list[str] = []
    for sent in sents:
        s_clean = _ALWAYS_MASK_NUM_RE.sub(" [UNIT_COUNT] ", sent)
        is_question_math = bool(re.search(r"\bhow\s+(?:many|much|long|old|far|tall)\b", sent, re.IGNORECASE))
        is_constraint_sent = bool(PLANNING_RE.search(_strip_cap_word_freq_for_plan(sent)) or PRECISION_RE.search(sent))
        if is_constraint_sent and not is_question_math:
            s_clean = UNIT_NUM_RE.sub(" [UNIT_COUNT] ", s_clean)
        masked_sents.append(s_clean)
    masked = " ".join(masked_sents) if masked_sents else UNIT_NUM_RE.sub(" [UNIT_COUNT] ", prompt)
    nums = STANDALONE_NUM_RE.findall(masked.replace(",", ""))
    phi_sym = int(len(nums) >= 2 and bool(MATH_CUE_RE.search(masked)))

    plan_clauses: list[str] = []
    prec_clauses: list[str] = []
    ordered_clauses: list[str] = []

    # Normalize "repeat the prompt" cleanly so injecting the reminder doesn't repeat itself recursively
    if REPEAT_PROMPT_RE.search(prompt):
        rep_clause = (
            "Repeat the user's complete original request word-for-word without change before answering."
        )
        prec_clauses.append(rep_clause)
        ordered_clauses.append(rep_clause)
    for sent in sents:
        if REPEAT_PROMPT_RE.search(sent):
            continue
        has_prec = bool(PRECISION_RE.search(sent))
        has_plan = bool(PLANNING_RE.search(_strip_cap_word_freq_for_plan(sent)))
        if has_prec or has_plan:
            ordered_clauses.append(sent)
            if has_plan and not has_prec:
                plan_clauses.append(sent)
            elif has_prec and not has_plan:
                prec_clauses.append(sent)
            else:
                plan_clauses.append(sent)
                prec_clauses.append(sent)

    # CRGC-style structured dual-constraint bridge on conflict prompts so neither rule gets clipped at 30 words
    if phi_plan == 1 and phi_prec == 1 and plan_clauses and prec_clauses and " ".join(plan_clauses) != " ".join(prec_clauses):
        p_txt = " ".join(plan_clauses)
        r_txt = " ".join(prec_clauses)
        # Allocate 26 content words (+4 label tokens = <=30 total words) proportional to need with guaranteed floor
        p_len = len(p_txt.split())
        r_len = len(r_txt.split())
        p_cap = min(p_len, 13 + max(0, 13 - r_len))
        r_cap = min(r_len, 26 - p_cap)
        joined = f"Structure: {_truncate_words(p_txt, p_cap)} | Format: {_truncate_words(r_txt, r_cap)}"
    else:
        joined = _truncate_words(" ".join(ordered_clauses), 30)

    return Gate1Output(
        phi_sym=phi_sym, phi_plan=phi_plan, phi_prec=phi_prec, anchor_clause=joined
    )


def _build_reanchor_block(
    truncated: bool,
    anchor_clause: str,
    anchor_locus: str,
    post_think_bridge: str | None = None,
) -> tuple[str, str]:
    """Returns (injected_close_block, visible_prefix_kept_in_scored_answer)."""
    term = P_TERM if truncated else ""
    if not anchor_clause:
        if post_think_bridge and anchor_locus == "post_stripped":
            return f"{term}\n</think>{post_think_bridge}", ""
        return f"{term}\n</think>\n", ""

    reminder_line = f"[Reminder: strictly follow: {anchor_clause}]"
    # pre_close: place check inside <think> just before </think> to ablate tag-boundary locus
    if anchor_locus == "pre_close":
        return f"{term}\nConstraint check: strictly follow: {anchor_clause}\n</think>\n", ""
    # post_stripped: deliver reminder right after </think> without polluting assistant's visible buffer
    if anchor_locus == "post_stripped":
        if post_think_bridge:
            return f"{term}\n</think>{post_think_bridge}", ""
        return f"{term}\n</think>\n{reminder_line}\n", ""
    # post_raw: leak reminder into the scored answer to quantify wrapper corruption on strict rules
    if anchor_locus == "post_raw":
        block = f"{term}\n</think>{post_think_bridge}" if post_think_bridge else f"{term}\n</think>\n{reminder_line}\n"
        return block, f"{reminder_line}\n"
    raise ValueError(f"Unsupported anchor_locus: {anchor_locus}")


class PresencePenaltyLogitsProcessor(LogitsProcessor):
    """Applies flat additive OpenAI/vLLM-style presence penalty to tokens generated after prompt_len."""

    def __init__(self, prompt_len: int, penalty: float):
        self.prompt_len = int(prompt_len)
        self.penalty = float(penalty)

    def __call__(
        self, input_ids: torch.LongTensor, scores: torch.FloatTensor
    ) -> torch.FloatTensor:
        if self.penalty == 0.0 or input_ids.shape[1] <= self.prompt_len:
            return scores
        gen_slice = input_ids[:, self.prompt_len :]
        for b_idx in range(gen_slice.shape[0]):
            seen = torch.unique(gen_slice[b_idx])
            scores[b_idx, seen] = scores[b_idx, seen] - self.penalty
        return scores


_QWEN35_KERNEL_NAMES = (
    "causal_conv1d_update",
    "causal_conv1d_fn",
    "torch_chunk_gated_delta_rule",
    "torch_recurrent_gated_delta_rule",
)


def _first_tensor(args: tuple[Any, ...], kwargs: dict[str, Any]) -> torch.Tensor | None:
    for val in args:
        if isinstance(val, torch.Tensor):
            return val
    for val in kwargs.values():
        if isinstance(val, torch.Tensor):
            return val
    return None


def _unwrap_kernel_fallback(fn: Any) -> Any:
    raw = fn
    seen: set[int] = set()
    while hasattr(raw, "__wrapped__") and id(raw) not in seen:
        seen.add(id(raw))
        raw = raw.__wrapped__
    return raw


_DELTANET_MODEL_MODULES: tuple[str, ...] = (
    "transformers.models.qwen3_5.modeling_qwen3_5",
    "transformers.models.qwen3_5_moe.modeling_qwen3_5_moe",
    "transformers.models.qwen4_moe.modeling_qwen4_moe",
    "transformers.models.qwen4.modeling_qwen4",
    "transformers.models.qwen4_exp.modeling_qwen4_exp",
)

QWEN4_VALID_REASONING_EFFORTS: tuple[str, ...] = ("off", "low", "high", "xhigh")


def is_qwen4_model(model_id: str) -> bool:
    """Returns True for Qwen4 / Qwen4-Exp hybrid DeltaNet + QSA MoE checkpoints."""
    low = str(model_id or "").lower()
    return "qwen4" in low or "qwen-4" in low or "qwen_4" in low


def is_fp8_model(model_id: str) -> bool:
    """Returns True for pre-quantized FP8 checkpoints (e.g., Qwen/Qwen4-35B-A3B-FP8)."""
    low = str(model_id or "").lower()
    return bool(re.search(r"(?:^|[-_/])fp8(?:$|[-_/])", low))


def resolve_model_input_device(model: Any, fallback: str | torch.device = "cpu") -> torch.device:
    """Resolves the concrete input-embedding device even under multi-GPU device_map or PLE CPU offload."""
    if model is not None:
        try:
            emb = model.get_input_embeddings()
            if emb is not None and hasattr(emb, "weight") and emb.weight.device.type != "meta":
                return emb.weight.device
        except Exception:
            pass
        try:
            for p in model.parameters():
                if p.device.type != "meta":
                    return p.device
        except Exception:
            pass
    fb = str(fallback or "cpu")
    if fb.lower() == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return torch.device(fb)


def _patch_transformers_int_device_type() -> None:
    """Works around transformers 5.25/5.26 hub_kernels.kernelize passing int GPU IDs to get_device_type()."""
    try:
        import transformers.utils.import_utils as _iu

        orig = getattr(_iu, "get_device_type", None)
        if orig is None or getattr(orig, "_cbarr_int_safe", False):
            return

        def _safe_get_device_type(device: Any = None, *args: Any, **kwargs: Any) -> str:
            if isinstance(device, int) and not isinstance(device, bool):
                device = (
                    torch.device(f"cuda:{device}")
                    if torch.cuda.is_available()
                    else torch.device("cpu")
                )
            return orig(device, *args, **kwargs)

        _safe_get_device_type._cbarr_int_safe = True  # type: ignore[attr-defined]
        _iu.get_device_type = _safe_get_device_type  # type: ignore[assignment]
        try:
            import transformers.integrations.hub_kernels as _hk

            if hasattr(_hk, "get_device_type"):
                _hk.get_device_type = _safe_get_device_type  # type: ignore[assignment]
        except Exception:
            pass
    except Exception:
        pass


def build_qwen4_ple_cpu_device_map(
    model_id: str,
    target_device: str = "cuda:0",
    local_files_only: bool = False,
) -> dict[str, Any] | str:
    """Builds a device_map placing Qwen4's 20.5B PLE n-gram table(s) on CPU while keeping MoE layers on GPU(s)."""
    from transformers import AutoConfig

    ple_layer_ids: list[int] = [2]
    num_layers = 40
    is_vlm = False
    try:
        cfg = AutoConfig.from_pretrained(
            model_id, local_files_only=local_files_only, trust_remote_code=True
        )
        text_cfg = cfg.get_text_config() if hasattr(cfg, "get_text_config") else getattr(cfg, "text_config", cfg)
        raw_ple = getattr(text_cfg, "ple_layer_ids", None)
        if raw_ple:
            ple_layer_ids = [int(x) for x in raw_ple]
        num_layers = int(getattr(text_cfg, "num_hidden_layers", num_layers))
        mtype = getattr(cfg, "model_type", None)
        if isinstance(mtype, str) and getattr(cfg, "vision_config", None) is not None:
            is_vlm = True
    except Exception:
        pass

    n_cuda = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if not str(target_device).lower().startswith("cuda") or n_cuda == 0:
        return {"": target_device}

    prefix = "model.language_model" if is_vlm else "model"
    if n_cuda == 1:
        dev_idx = int(target_device.split(":", 1)[1]) if ":" in target_device else 0
        dev_str = f"cuda:{dev_idx}"
        dmap: dict[str, Any] = {"": dev_str}
        if is_vlm:
            dmap["model.visual"] = "cpu"
        for pid in ple_layer_ids:
            dmap[f"{prefix}.layers.{pid - 1}.ple.ple_embedding.ngram_embedding"] = "cpu"
        return dmap

    # Multi-GPU balanced layer split (string device IDs avoid transformers 5.26 int get_device_type bug)
    last_dev = f"cuda:{n_cuda - 1}"
    dmap = {
        "": last_dev,
        f"{prefix}.embed_tokens": "cuda:0",
        f"{prefix}.norm": last_dev,
        "lm_head": last_dev,
    }
    if is_vlm:
        dmap["model.visual"] = "cpu"
    for layer_idx in range(num_layers):
        gpu_i = min(n_cuda - 1, (layer_idx * n_cuda) // max(1, num_layers))
        dmap[f"{prefix}.layers.{layer_idx}"] = f"cuda:{gpu_i}"
    for pid in ple_layer_ids:
        dmap[f"{prefix}.layers.{pid - 1}.ple.ple_embedding.ngram_embedding"] = "cpu"
    return dmap


def _should_auto_device_map(
    model_id: str,
    device: str,
    device_map: str | dict[str, Any] | None,
    offload_ple_cpu: bool,
) -> bool:
    if device_map is not None:
        return True
    if not str(device).lower().startswith("cuda") or not torch.cuda.is_available():
        return False
    if offload_ple_cpu and is_qwen4_model(model_id):
        return True
    if torch.cuda.device_count() > 1:
        # Multi-GPU worker slot (e.g., CUDA_VISIBLE_DEVICES=0,1 for Qwen4-35B-A3B): shard across visible GPUs.
        return True
    if is_qwen4_model(model_id):
        try:
            dev_idx = int(device.split(":", 1)[1]) if ":" in device else 0
            free_gb = float(torch.cuda.mem_get_info(dev_idx)[0]) / (1024.0**3)
            needed_gb = 64.0 if is_fp8_model(model_id) else 118.0
            if free_gb < needed_gb:
                return True
        except Exception:
            pass
    return False


def load_hf_tokenizer_and_model(
    model_id: str,
    *,
    device: str = "cuda",
    dtype: torch.dtype | str = torch.bfloat16,
    local_files_only: bool = False,
    device_map: str | dict[str, Any] | None = None,
    offload_ple_cpu: bool = False,
) -> tuple[Any, Any, torch.device]:
    """Unified HF tokenizer + model loader supporting Qwen3.5, Qwen4 (MoE/FP8/PLE), Qwen3, SmolLM3, and Nemotron-H."""
    low_id = str(model_id or "").lower()
    is_nem = "nemotron" in low_id
    is_q4 = is_qwen4_model(model_id)
    allow_remote_fallback = is_nem or is_q4

    env_dmap = os.environ.get("CBARR_DEVICE_MAP", "").strip()
    eff_device_map: str | dict[str, Any] | None = device_map if device_map is not None else (env_dmap or None)
    eff_offload_ple = bool(
        offload_ple_cpu or os.environ.get("CBARR_OFFLOAD_PLE_CPU", "").lower() in ("1", "true", "yes")
    )
    if not str(device).lower().startswith("cuda"):
        ensure_qwen35_device_safe_kernels()
    _patch_transformers_int_device_type()

    offline_env = os.environ.get("HF_HUB_OFFLINE", "").lower() in ("1", "true", "yes") or (
        os.environ.get("TRANSFORMERS_OFFLINE", "").lower() in ("1", "true", "yes")
    )
    use_local_only = bool(local_files_only or offline_env)

    # Pre-quantized FP8 checkpoints (e.g., Qwen/Qwen4-35B-A3B-FP8) load best with dtype="auto"
    # so HF's FineGrainedFP8Config stays in native FP8 instead of upcasting weights.
    eff_dtype: torch.dtype | str = "auto" if is_fp8_model(model_id) else dtype

    def _load_tok(local_only: bool) -> Any:
        # Qwen4 ships custom Python tokenization_qwen4.py / encoding_qwen4.py requiring trust_remote_code=True.
        rc_order = (True, False) if is_q4 else ((False, True) if allow_remote_fallback else (False,))
        last_exc: Exception | None = None
        for trust_rc in rc_order:
            try:
                kw: dict[str, Any] = {"local_files_only": local_only}
                if trust_rc:
                    kw["trust_remote_code"] = True
                return AutoTokenizer.from_pretrained(model_id, **kw)
            except Exception as exc:
                last_exc = exc
        assert last_exc is not None
        raise last_exc

    def _resolve_eff_dmap(local_only: bool) -> str | dict[str, Any] | None:
        if eff_device_map is not None:
            return eff_device_map
        if not _should_auto_device_map(model_id, device, None, eff_offload_ple):
            return None
        if is_q4 and eff_offload_ple:
            return build_qwen4_ple_cpu_device_map(
                model_id, target_device=device, local_files_only=local_only
            )
        if torch.cuda.is_available() and torch.cuda.device_count() >= 2:
            # Spread weights evenly across all assigned GPUs instead of packing GPU 0/1 to 100%
            return "balanced"
        return "auto"

    def _build_safe_max_memory(chosen_dmap: str | dict[str, Any] | None) -> dict[int | str, str] | None:
        """Reserves per-GPU VRAM headroom so transformers 5.26 MergeModulelist stacking and KV caches never OOM."""
        if not isinstance(chosen_dmap, str) or chosen_dmap not in ("auto", "balanced", "balanced_low_0"):
            return None
        if not torch.cuda.is_available():
            return None
        n_vis = torch.cuda.device_count()
        if n_vis < 1:
            return None
        mm: dict[int | str, str] = {}
        try:
            for gi in range(n_vis):
                free_gib = float(torch.cuda.mem_get_info(gi)[0]) / (1024.0**3)
                reserve_gib = 8.0 if free_gib >= 36.0 else (5.0 if free_gib >= 20.0 else 2.0)
                cap_gib = max(1, int(free_gib - reserve_gib))
                mm[gi] = f"{cap_gib}GiB"
        except Exception:
            return None
        mm["cpu"] = "256GiB"
        return mm

    def _load_model(local_only: bool) -> Any:
        # AutoModelForCausalLM loads Qwen3_5ForCausalLM / NemotronHForCausalLM natively (dropping vision heads).
        # Multimodal Qwen4 checkpoints (Qwen/Qwen4-35B-A3B[-FP8]) map to Qwen4MoeForConditionalGeneration via
        # AutoModelForImageTextToText / AutoModelForMultimodalLM when vision_config is present.
        chosen_dmap = _resolve_eff_dmap(local_only)
        safe_max_mem = _build_safe_max_memory(chosen_dmap)
        loader_classes: list[Any] = [AutoModelForCausalLM]
        if is_q4:
            import transformers as _tf

            vlm_classes: list[Any] = []
            for cls_name in ("AutoModelForImageTextToText", "AutoModelForMultimodalLM"):
                cls = getattr(_tf, cls_name, None)
                if cls is not None and cls not in vlm_classes:
                    vlm_classes.append(cls)
            prefer_vlm = False
            try:
                from transformers import AutoConfig

                q4_cfg = AutoConfig.from_pretrained(
                    model_id, local_files_only=local_only, trust_remote_code=True
                )
                mtype = getattr(q4_cfg, "model_type", None)
                if isinstance(mtype, str) and getattr(q4_cfg, "vision_config", None) is not None:
                    prefer_vlm = True
            except Exception:
                pass
            if prefer_vlm and vlm_classes:
                loader_classes = vlm_classes + [c for c in loader_classes if c not in vlm_classes]
            else:
                for cls in vlm_classes:
                    if cls not in loader_classes:
                        loader_classes.append(cls)

        allow_hf_kernels = os.environ.get("CBARR_USE_HF_KERNELS", "").lower() in ("1", "true", "yes")
        try:
            from transformers import PreTrainedModel as _PTM

            has_use_kernels_api = hasattr(_PTM, "set_use_kernels")
        except Exception:
            has_use_kernels_api = False

        def _attempt(cls: Any, trust_rc: bool) -> Any:
            extra: dict[str, Any] = {"local_files_only": local_only}
            if trust_rc:
                extra["trust_remote_code"] = True
            if chosen_dmap is not None:
                extra["device_map"] = chosen_dmap
                extra["low_cpu_mem_usage"] = True
            if safe_max_mem is not None:
                extra["max_memory"] = safe_max_mem
            # Transformers 5.26+ enables remote HF Hub kernel downloads (e.g. kernels-community/activation)
            # by default, which fails inside HF_HUB_OFFLINE=1 sharded workers after loading all weights.
            # Local fla + causal_conv1d kernels remain natively active without HF Hub remote kernels.
            if has_use_kernels_api and not allow_hf_kernels and (local_only or is_q4):
                extra["use_kernels"] = False
            try:
                return cls.from_pretrained(model_id, dtype=eff_dtype, **extra)
            except TypeError:
                extra_fallback = {k: v for k, v in extra.items() if k != "use_kernels"}
                try:
                    return cls.from_pretrained(model_id, dtype=eff_dtype, **extra_fallback)
                except TypeError:
                    return cls.from_pretrained(model_id, torch_dtype=eff_dtype, **extra_fallback)

        rc_order = (True, False) if is_q4 else ((False, True) if allow_remote_fallback else (False,))
        last_exc: Exception | None = None
        for cls in loader_classes:
            for trust_rc in rc_order:
                try:
                    return _attempt(cls, trust_rc)
                except (torch.OutOfMemoryError, MemoryError):
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    raise
                except Exception as exc:
                    err_msg = str(exc)
                    err_cls = type(exc)
                    # Drop traceback frames immediately so partially loaded multi-GPU weights are freed before retry
                    exc.__traceback__ = None
                    del exc
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    if "out of memory" in err_msg.lower():
                        raise err_cls(err_msg)
                    last_exc = RuntimeError(f"{err_cls.__name__}: {err_msg}")
        if is_q4 and last_exc is not None and "qwen4" in str(last_exc).lower():
            raise RuntimeError(
                f"Failed to load Qwen4 model {model_id!r} ({last_exc}). "
                "Qwen4 (qwen4_moe) requires transformers>=5.26.0: "
                "run `pip install --upgrade \"transformers>=5.26.0\"` "
                "(or `pip install git+https://github.com/huggingface/transformers.git`)."
            ) from last_exc
        assert last_exc is not None
        raise last_exc

    if is_q4 and not use_local_only:
        # Prefer local cached checkpoint files without setting HF_HUB_OFFLINE=1 (so lazy FP8 kernels stay online)
        try:
            tok = _load_tok(True)
        except Exception:
            tok = _load_tok(False)
        try:
            loaded = _load_model(True)
        except (torch.OutOfMemoryError, MemoryError):
            raise
        except Exception:
            loaded = _load_model(False)
    else:
        try:
            tok = _load_tok(use_local_only)
        except OSError:
            if use_local_only:
                raise
            tok = _load_tok(True)
        try:
            loaded = _load_model(use_local_only)
        except OSError:
            if use_local_only:
                raise
            loaded = _load_model(True)

    if getattr(loaded, "hf_device_map", None) is None:
        loaded = loaded.to(device)
    loaded = loaded.eval()
    in_dev = resolve_model_input_device(loaded, fallback=device)
    if in_dev.type != "cuda":
        ensure_qwen35_device_safe_kernels()
    return tok, loaded, in_dev


def ensure_qwen35_device_safe_kernels() -> bool:
    """Routes Qwen3.5 / Qwen4 Gated DeltaNet & conv1d ops to PyTorch fallback whenever inputs are not on CUDA."""
    found_any = False
    patched_any = False
    for mod_path in _DELTANET_MODEL_MODULES:
        try:
            qwen_mod = importlib.import_module(mod_path)
        except Exception:
            continue
        found_any = True
        for name in _QWEN35_KERNEL_NAMES:
            orig_fn = getattr(qwen_mod, name, None)
            if orig_fn is None or getattr(orig_fn, "_cbarr_device_safe", False):
                continue
            raw_fn = _unwrap_kernel_fallback(orig_fn)
            if raw_fn is orig_fn:
                continue
            sig = inspect.signature(raw_fn)
            accepts_var_kw = any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )
            allowed_kw = frozenset(
                k
                for k, p in sig.parameters.items()
                if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
            )

            def _make_guarded(
                fast_fn: Any,
                fallback_fn: Any,
                var_kw: bool,
                valid_kw: frozenset[str],
            ) -> Any:
                @functools.wraps(fast_fn)
                def _device_safe_kernel(*args: Any, **kwargs: Any) -> Any:
                    first_t = _first_tensor(args, kwargs)
                    if first_t is not None and not first_t.is_cuda:
                        safe_kw = (
                            kwargs if var_kw else {k: v for k, v in kwargs.items() if k in valid_kw}
                        )
                        return fallback_fn(*args, **safe_kw)
                    return fast_fn(*args, **kwargs)

                _device_safe_kernel._cbarr_device_safe = True  # type: ignore[attr-defined]
                _device_safe_kernel._cbarr_raw_fn = fallback_fn  # type: ignore[attr-defined]
                return _device_safe_kernel

            setattr(qwen_mod, name, _make_guarded(orig_fn, raw_fn, accepts_var_kw, allowed_kw))
            patched_any = True

    if not found_any:
        return False
    return patched_any or True


ensure_deltanet_device_safe_kernels = ensure_qwen35_device_safe_kernels


class CBARRDualModeEngine:
    """Normalized text-only inference wrapper for Qwen4, Qwen3.5, Qwen3, SmolLM3, and Nemotron-H backbones."""

    def __init__(
        self,
        model_id: str,
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        freeze_smollm3_date: str = "01 November 2026",
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 0,
        presence_penalty: float = 0.0,
        sampling_seed: int = 42,
        local_files_only: bool = False,
        stage2_bridge: str = "classic",
        reasoning_effort: str | None = None,
        device_map: str | dict[str, Any] | None = None,
        offload_ple_cpu: bool = False,
    ):
        if temperature < 0.0:
            raise ValueError(f"temperature must be >= 0.0, got {temperature}")
        if not (0.0 < top_p <= 1.0):
            raise ValueError(f"top_p must lie in (0.0, 1.0], got {top_p}")
        if int(top_k) < 0:
            raise ValueError(f"top_k must be >= 0, got {top_k}")
        if stage2_bridge not in ("classic", "solve_first"):
            raise ValueError(
                f"Unsupported stage2_bridge: {stage2_bridge!r}; choose 'classic' or 'solve_first'"
            )
        norm_effort: str | None = None
        if reasoning_effort is not None and str(reasoning_effort).strip():
            norm_effort = str(reasoning_effort).strip().lower()
            if norm_effort not in QWEN4_VALID_REASONING_EFFORTS:
                raise ValueError(
                    f"Unsupported reasoning_effort: {reasoning_effort!r}; "
                    f"choose one of {QWEN4_VALID_REASONING_EFFORTS}"
                )
        self.model_id = model_id
        low_id = model_id.lower()
        self.is_smollm3 = "smollm3" in low_id
        self.is_nemotron = "nemotron" in low_id
        self.is_qwen4 = is_qwen4_model(model_id)
        self.uses_system_think_toggle = self.is_smollm3 or self.is_nemotron
        self.freeze_smollm3_date = freeze_smollm3_date
        self.stage2_bridge = str(stage2_bridge)
        self.reasoning_effort = norm_effort
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.top_k = int(top_k)
        self.presence_penalty = float(presence_penalty)
        self.sampling_seed = int(sampling_seed)

        self.tok, self.model, resolved_dev = load_hf_tokenizer_and_model(
            model_id,
            device=device,
            dtype=dtype,
            local_files_only=local_files_only,
            device_map=device_map,
            offload_ple_cpu=offload_ple_cpu,
        )
        self.device = str(resolved_dev)

        raw_eos: list[int] = []
        for src in (
            self.tok.eos_token_id,
            getattr(self.model.generation_config, "eos_token_id", None),
        ):
            if isinstance(src, int):
                raw_eos.append(src)
            elif isinstance(src, (list, tuple)):
                raw_eos.extend(int(x) for x in src if x is not None)
        for tok_str in ("<|im_end|>", "<|endoftext|>", "<|end_of_text|>", "<|eot_id|>", "<SPECIAL_12>", "</s>"):
            tid = self.tok.convert_tokens_to_ids(tok_str)
            if isinstance(tid, int) and tid >= 0 and tid != self.tok.unk_token_id:
                raw_eos.append(tid)
        self.eos_ids: set[int] = set(raw_eos)

    def _apply_chat_template_compat(
        self,
        msgs: list[dict[str, str]],
        *,
        enable_thinking: bool,
    ) -> str:
        """Applies HF chat template with Qwen4 reasoning_effort and enable_thinking fallbacks."""
        is_q4 = bool(getattr(self, "is_qwen4", is_qwen4_model(str(getattr(self, "model_id", "")))))
        effort = getattr(self, "reasoning_effort", None)
        eff_val: str | None = None
        if not enable_thinking and is_q4:
            eff_val = "off"
        elif enable_thinking and effort is not None:
            eff_val = effort

        attempts: list[dict[str, Any]] = []
        if eff_val is not None:
            attempts.append({"enable_thinking": enable_thinking, "reasoning_effort": eff_val})
            attempts.append({"reasoning_effort": eff_val})
        attempts.append({"enable_thinking": enable_thinking})
        attempts.append({})

        last_exc: Exception | None = None
        for kw in attempts:
            try:
                return self.tok.apply_chat_template(
                    msgs,
                    tokenize=False,
                    add_generation_prompt=True,
                    **kw,
                )
            except (TypeError, ValueError) as exc:
                last_exc = exc
        assert last_exc is not None
        raise last_exc

    def build_prompt_prefix(
        self,
        user_prompt: str,
        enable_thinking: bool,
        system_prompt: str | None = None,
    ) -> str:
        # SmolLM3 and Nemotron-Nano-v2 honor /think or /no_think in the system prompt
        # (in addition to enable_thinking template kwargs).
        is_smol = bool(getattr(self, "is_smollm3", False))
        is_nem = bool(getattr(self, "is_nemotron", "nemotron" in str(getattr(self, "model_id", "")).lower()))
        use_sys_toggle = bool(getattr(self, "uses_system_think_toggle", is_smol or is_nem))
        msgs: list[dict[str, str]] = []
        if system_prompt is not None:
            sys_txt = system_prompt
            if use_sys_toggle and "/think" not in sys_txt and "/no_think" not in sys_txt:
                sys_txt = f"{sys_txt}\n{'/think' if enable_thinking else '/no_think'}"
            msgs.append({"role": "system", "content": sys_txt})
        elif use_sys_toggle:
            msgs.append({"role": "system", "content": "/think" if enable_thinking else "/no_think"})
        msgs.append({"role": "user", "content": user_prompt})

        rendered = self._apply_chat_template_compat(msgs, enable_thinking=enable_thinking)

        # Pin SmolLM3's system date header so prompts/caches remain reproducible across calendar days
        if is_smol and getattr(self, "freeze_smollm3_date", ""):
            rendered = re.sub(
                r"Today Date: [^\n]+", f"Today Date: {self.freeze_smollm3_date}", rendered
            )

        # Guarantee an explicit opening <think> tag when thinking is enabled, and ensure
        # non-thinking mode never ends on an unclosed <think> prompt suffix (e.g., Nemotron templates).
        if enable_thinking and system_prompt is None and not rendered.rstrip().endswith("<think>"):
            rendered += "<think>\n"
        elif not enable_thinking and is_nem and rendered.rstrip().endswith("<think>"):
            rendered = rendered.rstrip() + "\n</think>\n"
        return rendered

    def _render_turn2_user_bridge(self, user_instruction: str) -> str | None:
        """Wraps a post-</think> Turn-2 user instruction so greedy decoding never echoes it."""
        if not user_instruction or not hasattr(self.tok, "apply_chat_template"):
            return None
        sentinel_a = "__CBARR_PREV_ASST__"
        sentinel_u = "__CBARR_REANCHOR__"
        msgs: list[dict[str, str]] = []
        if getattr(self, "is_nemotron", False):
            msgs.append({"role": "system", "content": "/no_think"})
        msgs.extend([
            {"role": "user", "content": "__CBARR_ORIG_REQ__"},
            {"role": "assistant", "content": sentinel_a},
            {"role": "user", "content": sentinel_u},
        ])
        rendered = self._apply_chat_template_compat(msgs, enable_thinking=False)
        if sentinel_a not in rendered or sentinel_u not in rendered:
            return None
        bridge = rendered.split(sentinel_a, 1)[1]
        out_bridge = bridge.replace(sentinel_u, user_instruction, 1)
        if getattr(self, "is_nemotron", False) and out_bridge.rstrip().endswith("<think>"):
            out_bridge = out_bridge.rstrip() + "\n</think>\n"
        return out_bridge

    def _build_post_think_user_bridge(
        self, anchor_clause: str, truncated: bool = False
    ) -> str | None:
        """Builds Turn-2 non-thinking user bridge for constraint re-anchoring or truncated solve-first."""
        if anchor_clause:
            # Natural Turn-2 imperative (no bracket tags / negative priming) prevents echo & rule drift.
            msg = (
                "Now provide the complete final response to my first message above while "
                f"strictly following: {anchor_clause}"
            )
            return self._render_turn2_user_bridge(msg)
        if truncated and getattr(self, "stage2_bridge", "classic") == "solve_first":
            msg = (
                "Based on my original request and your notes above, work through any remaining "
                "steps clearly and concisely before stating your final answer."
            )
            return self._render_turn2_user_bridge(msg)
        return None

    def _build_reanchor_for_engine(
        self, truncated: bool, anchor_clause: str, anchor_locus: str
    ) -> tuple[str, str]:
        """Shared re-anchor builder used by both M2 (Phase 4-6) and Section 6 diagnostic controls."""
        want_anchor_bridge = bool(anchor_clause and anchor_locus in ("post_stripped", "post_raw"))
        want_solve_bridge = bool(
            not anchor_clause
            and truncated
            and anchor_locus == "post_stripped"
            and getattr(self, "stage2_bridge", "classic") == "solve_first"
        )
        bridge = (
            self._build_post_think_user_bridge(anchor_clause, truncated=truncated)
            if (want_anchor_bridge or want_solve_bridge)
            else None
        )
        return _build_reanchor_block(truncated, anchor_clause, anchor_locus, post_think_bridge=bridge)

    @torch.inference_mode()
    def _decode_generate_core(
        self,
        inp_ids: torch.LongTensor,
        attention_mask: torch.LongTensor,
        prompt_len_for_penalty: int,
        max_new_tokens: int,
        log_entropies: bool,
        seed_key: str,
        past_key_values: Any = None,
        return_past: bool = False,
    ) -> dict[str, Any]:
        """Executes HF model.generate from token IDs with optional KV/DeltaNet cache reuse."""
        if inp_ids.device.type != "cuda":
            ensure_qwen35_device_safe_kernels()
        t0 = time.perf_counter()
        cur_len = int(inp_ids.shape[1])
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "eos_token_id": sorted(self.eos_ids) if self.eos_ids else None,
            "pad_token_id": self.tok.pad_token_id or next(iter(self.eos_ids), 0),
            "return_dict_in_generate": True,
            "use_cache": True,
        }
        if log_entropies:
            # Prefer raw pre-warper logits (output_logits) so nucleus top_p warping never injects
            # -inf bins that corrupt Shannon entropy with 0 * (-inf) = NaN.
            gen_kwargs["output_logits"] = True
            gen_kwargs["output_scores"] = False
        else:
            gen_kwargs["output_scores"] = False
        if past_key_values is not None:
            gen_kwargs["past_key_values"] = past_key_values
        temperature = float(getattr(self, "temperature", 0.0))
        top_p = float(getattr(self, "top_p", 1.0))
        top_k = int(getattr(self, "top_k", 0))
        presence_penalty = float(getattr(self, "presence_penalty", 0.0))
        sampling_seed = int(getattr(self, "sampling_seed", 42))
        if temperature > 0.0:
            # Hash (sampling_seed, seed_key) without max_new_tokens so resume and S1 slicing match bit-for-bit.
            digest = hashlib.sha256(f"{sampling_seed}:{seed_key}".encode("utf-8")).digest()
            torch.manual_seed(int.from_bytes(digest[:8], "little") & ((1 << 63) - 1))
            gen_kwargs["do_sample"] = True
            gen_kwargs["temperature"] = temperature
            gen_kwargs["top_p"] = top_p
            if top_k > 0:
                gen_kwargs["top_k"] = top_k
            if presence_penalty != 0.0:
                gen_kwargs["logits_processor"] = LogitsProcessorList(
                    [PresencePenaltyLogitsProcessor(prompt_len_for_penalty, presence_penalty)]
                )
        else:
            gen_kwargs["do_sample"] = False

        try:
            out = self.model.generate(
                input_ids=inp_ids,
                attention_mask=attention_mask,
                **gen_kwargs,
            )
        except (TypeError, ValueError) as exc:
            if (isinstance(exc, TypeError) or "output_logits" in str(exc)) and gen_kwargs.pop(
                "output_logits", False
            ):
                gen_kwargs["output_scores"] = True
                out = self.model.generate(
                    input_ids=inp_ids,
                    attention_mask=attention_mask,
                    **gen_kwargs,
                )
            else:
                raise
        gen_ids = out.sequences[0, cur_len:].tolist()
        # Measure wall latency after D2H sequence materialization so async MPS/CUDA work is complete.
        latency_ms = (time.perf_counter() - t0) * 1000.0
        hit_eos = bool(gen_ids and gen_ids[-1] in self.eos_ids)

        # Measure entropy only across non-EOS content tokens so stopping punctuation doesn't skew stats
        content_len = len(gen_ids)
        while content_len > 0 and gen_ids[content_len - 1] in self.eos_ids:
            content_len -= 1

        step_entropies: list[float] = []
        raw_step_tensors = getattr(out, "logits", None) or getattr(out, "scores", None)
        if log_entropies and raw_step_tensors:
            for j in range(min(content_len, len(raw_step_tensors))):
                log_p = torch.log_softmax(raw_step_tensors[j][0].float(), dim=-1)
                p = torch.exp(log_p)
                # Guard against 0 * (-inf) = NaN when falling back to post-warper top_p scores
                terms = torch.where(p > 0.0, -p * log_p, torch.zeros_like(p))
                h_val = float(torch.sum(terms).item())
                step_entropies.append(h_val if math.isfinite(h_val) else 0.0)

        payload: dict[str, Any] = {
            "raw_text": self.tok.decode(gen_ids, skip_special_tokens=False),
            "gen_ids": gen_ids,
            "total_gen_tokens": len(gen_ids),
            "content_tokens": content_len,
            "hit_eos": hit_eos,
            "step_entropies": step_entropies,
            "latency_ms": latency_ms,
        }
        if return_past:
            payload["_kv_state"] = {
                "sequences": out.sequences,
                "past_key_values": getattr(out, "past_key_values", None),
                "prompt_len_for_penalty": prompt_len_for_penalty,
                "gen_ids": gen_ids,
            }
        return payload

    def _tokenize_formatted_prompt(self, prompt_str: str, in_dev: torch.device) -> Any:
        # Both Qwen4 and Nemotron-Nano-9B-v2 (add_bos_token=False in tokenizer_config.json,
        # yet tokenizer.json TemplateProcessing injects <s> if add_special_tokens=True) require
        # add_special_tokens=False so formatted chat templates match ext_deltanet_blend.py exactly.
        if getattr(self, "is_qwen4", False) or getattr(self, "is_nemotron", False):
            try:
                return self.tok(prompt_str, return_tensors="pt", add_special_tokens=False).to(in_dev)
            except TypeError:
                pass
        return self.tok(prompt_str, return_tensors="pt").to(in_dev)

    @torch.inference_mode()
    def _decode_raw(
        self, prompt_str: str, max_new_tokens: int, log_entropies: bool = False
    ) -> dict[str, Any]:
        in_dev = resolve_model_input_device(getattr(self, "model", None), fallback=self.device)
        inp = self._tokenize_formatted_prompt(prompt_str, in_dev)
        prompt_len = int(inp["input_ids"].shape[1])
        mask = inp.get("attention_mask")
        if mask is None:
            mask = torch.ones_like(inp["input_ids"])
        return self._decode_generate_core(
            inp_ids=inp["input_ids"],
            attention_mask=mask,
            prompt_len_for_penalty=prompt_len,
            max_new_tokens=max_new_tokens,
            log_entropies=log_entropies,
            seed_key=prompt_str,
        )

    @torch.inference_mode()
    def batch_decode_raw(
        self,
        prompt_strs: list[str],
        max_new_tokens: int,
        *,
        batch_size: int = 16,
        log_entropies: bool = False,
        seed_offset: int = 0,
    ) -> list[dict[str, Any]]:
        """Length-bucketed, left-padded batched HF generation with exact EOS trimming and OOM halving.

        Returns the exact same payload schema as ``_decode_raw`` in the input order of ``prompt_strs``.
        Falls back seamlessly to sequential ``_decode_raw`` if ``batch_size <= 1``, custom subclass
        overrides ``_decode_raw``, or a model-specific batched forward raises an incompatibility error.
        """
        n_total = len(prompt_strs)
        if n_total == 0:
            return []
        if (
            n_total == 1
            or int(batch_size) <= 1
            or type(self)._decode_raw is not CBARRDualModeEngine._decode_raw
        ):
            return [
                self._decode_raw(p, max_new_tokens=max_new_tokens, log_entropies=log_entropies)
                for p in prompt_strs
            ]

        in_dev = resolve_model_input_device(getattr(self, "model", None), fallback=self.device)
        if in_dev.type != "cuda":
            ensure_qwen35_device_safe_kernels()

        use_no_special = bool(getattr(self, "is_qwen4", False) or getattr(self, "is_nemotron", False))
        encoded_ids: list[list[int]] = []
        for p in prompt_strs:
            if use_no_special:
                try:
                    ids = list(self.tok.encode(p, add_special_tokens=False))
                except TypeError:
                    ids = list(self.tok.encode(p))
            else:
                ids = list(self.tok.encode(p))
            encoded_ids.append(ids)

        pad_id = (
            int(self.tok.pad_token_id)
            if getattr(self.tok, "pad_token_id", None) is not None
            else next(iter(self.eos_ids), 0)
        )
        # Sort by descending prompt length so each chunk has tightly matched lengths (minimal left pad)
        order = sorted(range(n_total), key=lambda i: len(encoded_ids[i]), reverse=True)
        results: list[dict[str, Any] | None] = [None] * n_total
        cur_bs = max(1, int(batch_size))
        pos_idx = 0
        chunk_num = 0
        batched_disabled = False

        while pos_idx < n_total:
            if batched_disabled or cur_bs <= 1:
                orig_i = order[pos_idx]
                results[orig_i] = self._decode_raw(
                    prompt_strs[orig_i],
                    max_new_tokens=max_new_tokens,
                    log_entropies=log_entropies,
                )
                pos_idx += 1
                continue

            sub_indices = order[pos_idx : pos_idx + cur_bs]
            b_len = len(sub_indices)
            if b_len == 1:
                orig_i = sub_indices[0]
                results[orig_i] = self._decode_raw(
                    prompt_strs[orig_i],
                    max_new_tokens=max_new_tokens,
                    log_entropies=log_entropies,
                )
                pos_idx += 1
                continue

            max_len = max(len(encoded_ids[i]) for i in sub_indices)
            inp_rows: list[list[int]] = []
            mask_rows: list[list[int]] = []
            for i in sub_indices:
                seq = encoded_ids[i]
                pad_n = max_len - len(seq)
                inp_rows.append(([pad_id] * pad_n) + seq)
                mask_rows.append(([0] * pad_n) + ([1] * len(seq)))

            inp_ids = torch.tensor(inp_rows, dtype=torch.long, device=in_dev)
            attn_mask = torch.tensor(mask_rows, dtype=torch.long, device=in_dev)

            gen_kwargs: dict[str, Any] = {
                "max_new_tokens": int(max_new_tokens),
                "eos_token_id": sorted(self.eos_ids) if self.eos_ids else None,
                "pad_token_id": pad_id,
                "return_dict_in_generate": True,
                "use_cache": True,
            }
            if log_entropies:
                gen_kwargs["output_logits"] = True
                gen_kwargs["output_scores"] = False
            else:
                gen_kwargs["output_scores"] = False

            temperature = float(getattr(self, "temperature", 0.0))
            top_p = float(getattr(self, "top_p", 1.0))
            top_k = int(getattr(self, "top_k", 0))
            presence_penalty = float(getattr(self, "presence_penalty", 0.0))
            sampling_seed = int(getattr(self, "sampling_seed", 42))
            if temperature > 0.0:
                seed_tag = f"{sampling_seed}:{seed_offset}:{chunk_num}:{sub_indices[0]}"
                digest = hashlib.sha256(seed_tag.encode("utf-8")).digest()
                torch.manual_seed(int.from_bytes(digest[:8], "little") & ((1 << 63) - 1))
                gen_kwargs["do_sample"] = True
                gen_kwargs["temperature"] = temperature
                gen_kwargs["top_p"] = top_p
                if top_k > 0:
                    gen_kwargs["top_k"] = top_k
                if presence_penalty != 0.0:
                    gen_kwargs["logits_processor"] = LogitsProcessorList(
                        [PresencePenaltyLogitsProcessor(max_len, presence_penalty)]
                    )
            else:
                gen_kwargs["do_sample"] = False

            try:
                t0 = time.perf_counter()
                try:
                    out = self.model.generate(
                        input_ids=inp_ids,
                        attention_mask=attn_mask,
                        **gen_kwargs,
                    )
                except (TypeError, ValueError) as exc:
                    if (isinstance(exc, TypeError) or "output_logits" in str(exc)) and gen_kwargs.pop(
                        "output_logits", False
                    ):
                        gen_kwargs["output_scores"] = True
                        out = self.model.generate(
                            input_ids=inp_ids,
                            attention_mask=attn_mask,
                            **gen_kwargs,
                        )
                    else:
                        raise
                batch_lat_ms = (time.perf_counter() - t0) * 1000.0
                raw_step_tensors = getattr(out, "logits", None) or getattr(out, "scores", None)
                per_item_lat = batch_lat_ms / float(b_len)

                for lane, orig_i in enumerate(sub_indices):
                    raw_seq = out.sequences[lane, max_len:].tolist()
                    # Trim strictly at the first EOS so right-side batch padding never leaks into token counts
                    gen_ids: list[int] = []
                    hit_eos = False
                    for tid in raw_seq:
                        tid_i = int(tid)
                        gen_ids.append(tid_i)
                        if tid_i in self.eos_ids:
                            hit_eos = True
                            break
                    content_len = len(gen_ids)
                    while content_len > 0 and gen_ids[content_len - 1] in self.eos_ids:
                        content_len -= 1

                    step_entropies: list[float] = []
                    if log_entropies and raw_step_tensors:
                        for j in range(min(content_len, len(raw_step_tensors))):
                            log_p = torch.log_softmax(raw_step_tensors[j][lane].float(), dim=-1)
                            p = torch.exp(log_p)
                            terms = torch.where(p > 0.0, -p * log_p, torch.zeros_like(p))
                            h_val = float(torch.sum(terms).item())
                            step_entropies.append(h_val if math.isfinite(h_val) else 0.0)

                    results[orig_i] = {
                        "raw_text": self.tok.decode(gen_ids, skip_special_tokens=False),
                        "gen_ids": gen_ids,
                        "total_gen_tokens": len(gen_ids),
                        "content_tokens": content_len,
                        "hit_eos": hit_eos,
                        "step_entropies": step_entropies,
                        "latency_ms": per_item_lat,
                    }
                del out, inp_ids, attn_mask
                pos_idx += b_len
                chunk_num += 1
            except (torch.OutOfMemoryError, MemoryError):
                del inp_ids, attn_mask
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                cur_bs = max(1, cur_bs // 2)
                print(
                    f"[engine.batch_decode_raw] OOM -> halving batch_size to {cur_bs} and retrying.",
                    flush=True,
                )
            except Exception as exc:
                del inp_ids, attn_mask
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                batched_disabled = True
                print(
                    f"[engine.batch_decode_raw] Batched generate error ({type(exc).__name__}: {exc}); "
                    f"falling back to sequential _decode_raw.",
                    flush=True,
                )

        return [r for r in results if r is not None]

    @torch.inference_mode()
    def _decode_raw_stateful(
        self, prompt_str: str, max_new_tokens: int, log_entropies: bool = False
    ) -> dict[str, Any]:
        """Runs _decode_raw while preserving Stage-1 past_key_values when using the native backend."""
        if type(self)._decode_raw is not CBARRDualModeEngine._decode_raw:
            return self._decode_raw(prompt_str, max_new_tokens=max_new_tokens, log_entropies=log_entropies)
        in_dev = resolve_model_input_device(getattr(self, "model", None), fallback=self.device)
        inp = self._tokenize_formatted_prompt(prompt_str, in_dev)
        prompt_len = int(inp["input_ids"].shape[1])
        mask = inp.get("attention_mask")
        if mask is None:
            mask = torch.ones_like(inp["input_ids"])
        return self._decode_generate_core(
            inp_ids=inp["input_ids"],
            attention_mask=mask,
            prompt_len_for_penalty=prompt_len,
            max_new_tokens=max_new_tokens,
            log_entropies=log_entropies,
            seed_key=prompt_str,
            return_past=True,
        )

    @torch.inference_mode()
    def _decode_continue_from_state(
        self,
        kv_state: dict[str, Any] | None,
        fallback_prompt_str: str,
        append_str: str,
        max_new_tokens: int,
    ) -> dict[str, Any]:
        """Continues decoding from a live Stage-1 KV/DeltaNet cache, or falls back cleanly to _decode_raw."""
        if (
            kv_state is None
            or kv_state.get("past_key_values") is None
            or type(self)._decode_raw is not CBARRDualModeEngine._decode_raw
        ):
            return self._decode_raw(fallback_prompt_str, max_new_tokens=max_new_tokens, log_entropies=False)
        seq = kv_state["sequences"]
        if append_str:
            add_ids = self.tok.encode(append_str, add_special_tokens=False)
            if add_ids:
                add_t = torch.tensor([add_ids], dtype=seq.dtype, device=seq.device)
                seq = torch.cat([seq, add_t], dim=1)
        attn_mask = torch.ones_like(seq)
        try:
            return self._decode_generate_core(
                inp_ids=seq,
                attention_mask=attn_mask,
                prompt_len_for_penalty=int(kv_state["prompt_len_for_penalty"]),
                max_new_tokens=max_new_tokens,
                log_entropies=False,
                seed_key=fallback_prompt_str,
                past_key_values=kv_state["past_key_values"],
                return_past=False,
            )
        except (torch.OutOfMemoryError, MemoryError):
            raise
        except Exception:
            return self._decode_raw(fallback_prompt_str, max_new_tokens=max_new_tokens, log_entropies=False)

    def _slice_precomputed_s1(
        self, b1b_s1: dict[str, Any] | None, budget_b: int
    ) -> dict[str, Any] | None:
        """Slices deterministic greedy Stage-1 tokens from B1b (B=2048) down to budget_b."""
        if not b1b_s1:
            return None
        full_ids = b1b_s1.get("gen_ids")
        if not full_ids:
            return None
        b1b_hit_eos = bool(b1b_s1.get("hit_eos", False))
        if len(full_ids) < budget_b and not b1b_hit_eos:
            return None
        s1_ids = list(full_ids[:budget_b])
        hit_eos = bool(b1b_hit_eos and len(full_ids) <= budget_b)
        content_len = len(s1_ids)
        while content_len > 0 and s1_ids[content_len - 1] in self.eos_ids:
            content_len -= 1
        full_lat = float(b1b_s1.get("latency_ms", 0.0))
        s1_lat = full_lat * (len(s1_ids) / max(1, len(full_ids)))
        return {
            "raw_text": self.tok.decode(s1_ids, skip_special_tokens=False),
            "total_gen_tokens": len(s1_ids),
            "content_tokens": content_len,
            "hit_eos": hit_eos,
            "step_entropies": [],
            "latency_ms": s1_lat,
        }

    def run_direct_non_thinking(self, prompt: str, max_new_tokens: int = 1024) -> dict[str, Any]:
        """Executes B0 (Always Non-Thinking) or Gate-1 pure-precision bypass in 1.0 call (Patch D14: 1024)."""
        pref = self.build_prompt_prefix(prompt, enable_thinking=False)
        res = self._decode_raw(pref, max_new_tokens=max_new_tokens, log_entropies=False)
        a_final = strip_special_end_tokens(res["raw_text"]).strip()
        return {
            "t_think": "",
            "a_final": a_final,
            "T_probe": 0,
            "T_think": 0,
            "T_wasted": 0,
            "T_inj": 0,
            "T_final": res["total_gen_tokens"],
            "T_total": res["total_gen_tokens"],
            "calls": 1,
            "truncated": False,
            "think_exhausted": False,
            "latency_ms": res["latency_ms"],
        }

    def run_prompted_mode(
        self, prompt: str, mode: str, max_new_tokens: int = 2048
    ) -> dict[str, Any]:
        """Executes B1a (Prompted Step-by-Step CoT) or B2a (Self-Selective Prompting)."""
        if mode == "B1a_cot":
            sys_p = (
                "Think step by step to solve the user's request, then write 'Final Answer:' "
                "followed strictly by your final response."
            )
        elif mode == "B2a_self_select":
            sys_p = (
                "Decide whether this task benefits from step-by-step reasoning. If yes, reason "
                "briefly and then write 'Final Answer:' followed by your response. If direct "
                "answering is better (such as strict formatting constraints), write 'Final Answer:' "
                "immediately followed by your response."
            )
        else:
            raise ValueError(f"Unsupported prompted mode: {mode}")

        pref = self.build_prompt_prefix(prompt, enable_thinking=False, system_prompt=sys_p)
        res = self._decode_raw(pref, max_new_tokens=max_new_tokens, log_entropies=False)
        cleaned = strip_special_end_tokens(res["raw_text"])
        if "Final Answer:" in cleaned:
            cot_part, ans_part = cleaned.rsplit("Final Answer:", 1)
            t_cot_toks = len(self.tok.encode(cot_part, add_special_tokens=False))
            t_final_toks = max(0, res["total_gen_tokens"] - t_cot_toks)
            return {
                "t_think": cot_part.strip(),
                "a_final": ans_part.strip(),
                "T_probe": 0,
                "T_think": t_cot_toks,
                "T_wasted": 0,
                "T_inj": 0,
                "T_final": t_final_toks,
                "T_total": res["total_gen_tokens"],
                "calls": 1,
                "truncated": not res["hit_eos"],
                "think_exhausted": False,
                "latency_ms": res["latency_ms"],
            }
        return {
            "t_think": "",
            "a_final": cleaned.strip(),
            "T_probe": 0,
            "T_think": 0,
            "T_wasted": 0,
            "T_inj": 0,
            "T_final": res["total_gen_tokens"],
            "T_total": res["total_gen_tokens"],
            "calls": 1,
            "truncated": not res["hit_eos"],
            "think_exhausted": False,
            "latency_ms": res["latency_ms"],
        }

    def _prefix_inertia_flag(
        self,
        res: dict[str, Any],
        clean_fast: str,
        concise_probe: bool,
        horizon_k: int,
    ) -> int:
        """Computes Thinking Inertia on the first <= horizon_k probe tokens for GlimpRouter ablation."""
        gen_ids = res.get("gen_ids")
        if isinstance(gen_ids, list) and gen_ids:
            sub_ids = [t for t in gen_ids[:horizon_k] if t not in self.eos_ids]
            sub_txt = strip_special_end_tokens(self.tok.decode(sub_ids, skip_special_tokens=False)).lower()
            n_toks = len(sub_ids)
        else:
            words = clean_fast.lower().split()
            sub_txt = " ".join(words[:horizon_k])
            n_toks = min(int(res["content_tokens"]), horizon_k)
        return int((concise_probe and n_toks > min(16, horizon_k)) or any(w in sub_txt for w in INERTIA_MARKERS))

    def run_gate2_fast_probe(
        self, prompt: str, g1: Gate1Output | None = None, probe_tokens: int = 32
    ) -> dict[str, Any]:
        """Runs <=32-token non-thinking uncertainty probe with sub-trajectory GlimpRouter horizons."""
        g1 = g1 or run_gate1_lexical(prompt)
        # Only flag concise_probe for I_inertia; leave ans_prefix empty so math/MC outputs
        # are not corrupted by Markdown '#### ' H4 headers or forced 'Answer: 1.' numbering.
        is_mc = "(A)" in prompt and "(B)" in prompt
        is_pure_math = bool(g1.phi_sym and not g1.phi_prec and not g1.phi_plan)
        ans_prefix = ""

        base_pref = self.build_prompt_prefix(prompt, enable_thinking=False) + ans_prefix
        use_stateful = type(self)._decode_raw is CBARRDualModeEngine._decode_raw
        res = (
            self._decode_raw_stateful(base_pref, max_new_tokens=probe_tokens, log_entropies=True)
            if use_stateful
            else self._decode_raw(base_pref, max_new_tokens=probe_tokens, log_entropies=True)
        )
        ents = res["step_entropies"]
        clean_fast = strip_special_end_tokens(res["raw_text"]).strip()
        low = clean_fast.lower()

        # Detect Thinking Inertia: verbose non-thinking starts on MC/math or CoT discourse cues
        concise_probe = is_mc or is_pure_math
        inertia = int(
            (concise_probe and res["content_tokens"] > 16)
            or any(w in low for w in INERTIA_MARKERS)
        )

        def _h_stats(k: int) -> tuple[float, float]:
            sub = ents[:k]
            if not sub:
                return 0.0, 0.0
            return float(np.mean(sub)), float(np.max(sub))

        h4_mean, h4_max = _h_stats(4)
        h8_mean, h8_max = _h_stats(8)
        h16_mean, h16_max = _h_stats(16)
        h_first = float(ents[0]) if ents else 0.0

        return {
            "base_pref": base_pref,
            "ans_prefix": ans_prefix,
            "probe_raw_text": res["raw_text"],
            "fast_answer": (ans_prefix + clean_fast).strip(),
            "hit_eos": res["hit_eos"],
            "T_probe": res["total_gen_tokens"],
            "m_content": res["content_tokens"],
            "H_first": h_first,
            "H_1": h_first,
            "H_4_mean": h4_mean,
            "H_4_max": h4_max,
            "H_8_mean": h8_mean,
            "H_8_max": h8_max,
            "H_16_mean": h16_mean,
            "H_16_max": h16_max,
            "H_mean": float(np.mean(ents)) if ents else 0.0,
            "H_max": float(np.max(ents)) if ents else 0.0,
            "step_entropies": ents,
            "I_inertia": inertia,
            "I_inertia_4": self._prefix_inertia_flag(res, clean_fast, concise_probe, 4),
            "I_inertia_8": self._prefix_inertia_flag(res, clean_fast, concise_probe, 8),
            "I_inertia_16": self._prefix_inertia_flag(res, clean_fast, concise_probe, 16),
            "latency_ms": res["latency_ms"],
            "_kv_state": res.get("_kv_state"),
        }

    def complete_fast_probe(
        self, probe_out: dict[str, Any], max_ans_tokens: int = 1024
    ) -> dict[str, Any]:
        """Completes a non-escalated Gate-2 probe if 32 tokens did not yet reach EOS (Patch D14: 1024)."""
        kv_state = probe_out.pop("_kv_state", None)
        if probe_out["hit_eos"] or max_ans_tokens <= probe_out["T_probe"]:
            return {
                "t_think": "",
                "a_final": probe_out["fast_answer"],
                "T_probe": 0,
                "T_think": 0,
                "T_wasted": 0,
                "T_inj": 0,
                "T_final": probe_out["T_probe"],
                "T_total": probe_out["T_probe"],
                "calls": 1,
                "truncated": not probe_out["hit_eos"],
                "think_exhausted": False,
                "latency_ms": probe_out["latency_ms"],
            }
        rem = max_ans_tokens - probe_out["T_probe"]
        cont_pref = probe_out["base_pref"] + probe_out["probe_raw_text"]
        s_rem = self._decode_continue_from_state(
            kv_state=kv_state,
            fallback_prompt_str=cont_pref,
            append_str="",
            max_new_tokens=rem,
        )
        if kv_state is not None and kv_state.get("gen_ids") is not None and s_rem.get("gen_ids") is not None:
            raw_combined = self.tok.decode(
                list(kv_state["gen_ids"]) + list(s_rem["gen_ids"]),
                skip_special_tokens=False,
            )
        else:
            raw_combined = probe_out["probe_raw_text"] + s_rem["raw_text"]
        combined = probe_out["ans_prefix"] + strip_special_end_tokens(raw_combined)
        tot_toks = probe_out["T_probe"] + s_rem["total_gen_tokens"]
        return {
            "t_think": "",
            "a_final": combined.strip(),
            "T_probe": 0,
            "T_think": 0,
            "T_wasted": 0,
            "T_inj": 0,
            "T_final": tot_toks,
            "T_total": tot_toks,
            "calls": 1,
            "truncated": not s_rem["hit_eos"],
            "think_exhausted": False,
            "latency_ms": probe_out["latency_ms"] + s_rem["latency_ms"],
        }

    def run_capped_think_and_anchor(
        self,
        prompt: str,
        budget_b: int,
        anchor_clause: str = "",
        max_ans_tokens: int = 1024,
        allow_budget_force: bool = True,
        anchor_locus: str = "post_stripped",
        precomputed_b1b_s1: dict[str, Any] | None = None,
        out_s1_cache: dict[str, Any] | None = None,
        s2_memo: dict[tuple[str, int], dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Executes capped <think> (B in {64, 128, 250}) + P_TERM + Post/Pre-</think> re-anchoring."""
        pref = self.build_prompt_prefix(prompt, enable_thinking=True)
        s1 = self._slice_precomputed_s1(precomputed_b1b_s1, budget_b)
        can_reuse_s1_kv = (
            s1 is None
            and precomputed_b1b_s1 is None
            and s2_memo is None
            and out_s1_cache is None
            and type(self)._decode_raw is CBARRDualModeEngine._decode_raw
        )
        if s1 is None:
            s1 = (
                self._decode_raw_stateful(pref, max_new_tokens=budget_b, log_entropies=False)
                if can_reuse_s1_kv
                else self._decode_raw(pref, max_new_tokens=budget_b, log_entropies=False)
            )
        s1_kv_state = s1.pop("_kv_state", None)
        if out_s1_cache is not None:
            out_s1_cache.clear()
            out_s1_cache.update(s1)
        raw1 = s1["raw_text"]
        clean_raw1 = re.sub(r"^\s*<think>\s*", "", raw1)

        if "</think>" in clean_raw1:
            t_think, t_after = clean_raw1.split("</think>", 1)
            t_think_toks = len(self.tok.encode(t_think, add_special_tokens=False))
            # Branch 1: model closed </think> and finished answer cleanly with no re-anchor needed
            if not anchor_clause and s1["hit_eos"]:
                t_final_clean = strip_special_end_tokens(t_after).lstrip("\n").strip()
                t_final_toks = max(0, s1["total_gen_tokens"] - t_think_toks)
                return {
                    "t_think": t_think,
                    "a_final": t_final_clean,
                    "T_probe": 0,
                    "T_think": t_think_toks,
                    "T_wasted": 0,
                    "T_inj": 0,
                    "T_final": t_final_toks,
                    "T_total": s1["total_gen_tokens"],
                    "calls": 1,
                    "truncated": False,
                    "think_exhausted": False,
                    "latency_ms": s1["latency_ms"],
                }
            # Branch 2: closed </think> inside budget_b, but answer hit budget_b before EOS -> continue answer
            if not anchor_clause and not s1["hit_eos"]:
                after_clean_toks = max(0, s1["total_gen_tokens"] - t_think_toks)
                rem_ans = max(1, max_ans_tokens - after_clean_toks)
                cont2_pref = pref + clean_raw1
                memo2_key = (cont2_pref, int(rem_ans))
                if s2_memo is not None and memo2_key in s2_memo:
                    s2 = s2_memo[memo2_key]
                else:
                    s2 = self._decode_continue_from_state(
                        kv_state=s1_kv_state if not raw1.lstrip().startswith("<think>") else None,
                        fallback_prompt_str=cont2_pref,
                        append_str="",
                        max_new_tokens=rem_ans,
                    )
                    if s2_memo is not None:
                        s2_memo[memo2_key] = s2
                a_final = strip_special_end_tokens(t_after + s2["raw_text"]).lstrip("\n").strip()
                tot = s1["total_gen_tokens"] + s2["total_gen_tokens"]
                return {
                    "t_think": t_think,
                    "a_final": a_final,
                    "T_probe": 0,
                    "T_think": t_think_toks,
                    "T_wasted": 0,
                    "T_inj": 0,
                    "T_final": after_clean_toks + s2["total_gen_tokens"],
                    "T_total": tot,
                    "calls": 1,
                    "truncated": False,
                    "think_exhausted": False,
                    "latency_ms": s1["latency_ms"] + s2["latency_ms"],
                }

            # Branch 3: closed </think> naturally, but we discard post-</think> draft and re-anchor
            s1_kv_state = None
            t_wasted = max(0, s1["total_gen_tokens"] - t_think_toks)
            close_block, vis_prefix = self._build_reanchor_for_engine(
                False, anchor_clause, anchor_locus
            )
            cont_prefix = pref + t_think + close_block
            truncated = False
        else:
            # Unbudgeted B1b mode returns think_exhausted=True when B=2048 runs out inside <think>
            if not allow_budget_force:
                return {
                    "t_think": strip_special_end_tokens(clean_raw1),
                    "a_final": "",
                    "T_probe": 0,
                    "T_think": s1["total_gen_tokens"],
                    "T_wasted": 0,
                    "T_inj": 0,
                    "T_final": 0,
                    "T_total": s1["total_gen_tokens"],
                    "calls": 1,
                    "truncated": True,
                    "think_exhausted": True,
                    "latency_ms": s1["latency_ms"],
                }
            # Budgeted M2 mode: force-close <think> via P_TERM + optional constraint reminder
            t_think = strip_special_end_tokens(clean_raw1)
            t_think_toks = s1["total_gen_tokens"]
            t_wasted = 0
            close_block, vis_prefix = self._build_reanchor_for_engine(
                True, anchor_clause, anchor_locus
            )
            cont_prefix = pref + t_think + close_block
            truncated = True

        t_inj_toks = len(self.tok.encode(close_block, add_special_tokens=False))
        memo_key = (cont_prefix, int(max_ans_tokens))
        if s2_memo is not None and memo_key in s2_memo:
            s2 = s2_memo[memo_key]
        else:
            can_cont_trunc = (
                s1_kv_state is not None
                and truncated
                and not s1["hit_eos"]
                and not raw1.lstrip().startswith("<think>")
            )
            s2 = self._decode_continue_from_state(
                kv_state=s1_kv_state if can_cont_trunc else None,
                fallback_prompt_str=cont_prefix,
                append_str=close_block,
                max_new_tokens=max_ans_tokens,
            )
            if s2_memo is not None:
                s2_memo[memo_key] = s2
        s2_clean = strip_special_end_tokens(s2["raw_text"]).lstrip("\n").strip()
        a_final = f"{vis_prefix}{s2_clean}".strip() if vis_prefix else s2_clean
        tot = t_think_toks + t_wasted + t_inj_toks + s2["total_gen_tokens"]
        return {
            "t_think": t_think,
            "a_final": a_final,
            "T_probe": 0,
            "T_think": t_think_toks,
            "T_wasted": t_wasted,
            "T_inj": t_inj_toks,
            "T_final": s2["total_gen_tokens"],
            "T_total": tot,
            "calls": 1,
            "truncated": truncated,
            "think_exhausted": False,
            "latency_ms": s1["latency_ms"] + s2["latency_ms"],
        }

    def run_diagnostic_control(
        self, prompt: str, cached_t_think: str, math_filler_pool_ids: list[int], mode: str
    ) -> str:
        """Executes Causal Diagnostic Controls (Trace Stripping vs. Post-Think Re-Anchoring + A2/B1/B3)."""
        pref = self.build_prompt_prefix(prompt, enable_thinking=True)
        g1 = run_gate1_lexical(prompt)
        reminder_line = f"[Reminder: strictly follow: {g1.anchor_clause}]"

        # Each mode holds E_hurt item & cached_t_think fixed to isolate recency vs. interference:
        if mode == "A1_strip":
            # Delete <think> completely (0 distance, 0 interference)
            clamped = self.build_prompt_prefix(prompt, enable_thinking=False)
        elif mode in ("B2a_post_anchor", "B2b_post_raw"):
            # Keep <think> intact; restore post-</think> recency cleanly (B2b keeps visible wrapper in a_final)
            locus = "post_stripped" if mode == "B2a_post_anchor" else "post_raw"
            close_block, _ = self._build_reanchor_for_engine(False, g1.anchor_clause, locus)
            clamped = f"{pref}{cached_t_think}{close_block}"
        elif mode == "B1_pre_anchor":
            # Test pre-</think> injection locus before the closing tag
            clamped = (
                f"{pref}{cached_t_think}\n"
                f"Constraint check: strictly follow: {g1.anchor_clause}\n</think>\n"
            )
        elif mode == "A2_math_swap":
            # Match token length of cached_t_think using off-task GSM8K math rationales
            n_toks = len(self.tok.encode(cached_t_think, add_special_tokens=False))
            repeats = (n_toks // max(1, len(math_filler_pool_ids))) + 1
            pooled = (math_filler_pool_ids * repeats)[:n_toks]
            matched_math = self.tok.decode(pooled, skip_special_tokens=True)
            clamped = f"{pref}{matched_math}\n</think>\n"
        elif mode == "B3_early_cut_no_anchor":
            # Truncate at first reflection pivot (or midpoint) without reminder to halve context distance
            m = REFLECTION_SPLIT_RE.search(cached_t_think[32:]) if len(cached_t_think) > 32 else None
            prefix_think = (
                cached_t_think[: 32 + m.start()] if m else cached_t_think[: len(cached_t_think) // 2]
            )
            clamped = f"{pref}{prefix_think}{P_TERM}\n</think>\n"
        else:
            raise ValueError(f"Unknown diagnostic control mode: {mode}")

        # Patch D14: max_new_tokens=1024
        out = self._decode_raw(clamped, max_new_tokens=1024, log_entropies=False)
        res_clean = strip_special_end_tokens(out["raw_text"]).lstrip("\n").strip()
        if mode == "B2b_post_raw":
            return f"{reminder_line}\n{res_clean}"
        return res_clean


# Backward-compatible alias for scripts/tests referencing DualModeEngine
DualModeEngine = CBARRDualModeEngine
