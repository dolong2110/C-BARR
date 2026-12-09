"""High-throughput OpenAI-compatible vLLM / SGLang engine backend for C-BARR.

Subclasses `CBARRDualModeEngine` and overrides `_decode_raw` to route pre-rendered
chat-template prompts through one or more local vLLM / SGLang `/v1/completions`
replicas (with CUDA graphs, fused FP8 MoE, continuous batching, prefix caching,
and optional Qwen 4 MTP speculative decoding), while reusing 100% of C-BARR's
exact prompt templates, turn-delimited Stage-2 bridging, Stage-1 token slicing,
and deterministic graders.

PyTorch-tensor-only stages (DeltaNet/Mamba-2/QSA DynamicCache surgery in Stage 2/3
and hidden-state Prefill MLP in Stage 7) remain on native Hugging Face PyTorch.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

_DIRECT_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1", "0.0.0.0"})


def _urlopen_compat(req: urllib.request.Request, *, timeout: float) -> Any:
    """Opens HTTP requests while bypassing HTTP_PROXY for local loopback vLLM/SGLang replicas."""
    host = (urllib.parse.urlparse(req.full_url).hostname or "").lower()
    if host in _LOOPBACK_HOSTS:
        return _DIRECT_OPENER.open(req, timeout=timeout)
    return urllib.request.urlopen(req, timeout=timeout)

from transformers import AutoTokenizer

from src.engine import (
    CBARRDualModeEngine,
    QWEN4_VALID_REASONING_EFFORTS,
    is_qwen4_model,
)


def parse_vllm_urls(
    raw: str | list[str] | tuple[str, ...] | None = None,
    *,
    allow_env_fallback: bool = True,
) -> list[str]:
    """Parses comma-separated or list-valued vLLM / SGLang base URLs (optionally falling back to env).

    Passing `raw=""`, `raw=[]`, or `raw="none"` / `"off"` / `"hf"` disables vLLM explicitly without
    consulting `CBARR_VLLM_URLS` when `allow_env_fallback=False` (or whenever a disable sentinel is given).
    """
    if isinstance(raw, str):
        stripped = raw.strip()
        if stripped.lower() in ("none", "off", "false", "hf", "disabled"):
            return []
        if not stripped:
            if not allow_env_fallback:
                return []
            raw = None
    elif raw is not None and not isinstance(raw, str):
        parts_in = [str(p).strip().rstrip("/") for p in raw if str(p).strip()]
        if not parts_in and not allow_env_fallback:
            return []
        if not parts_in:
            raw = None
        else:
            raw = parts_in
    if raw is None:
        if not allow_env_fallback:
            return []
        env_raw = os.environ.get("CBARR_VLLM_URLS", "").strip() or os.environ.get("CBARR_VLLM_URL", "").strip()
        if not env_raw or env_raw.lower() in ("none", "off", "false", "hf", "disabled"):
            return []
        raw = env_raw
    if isinstance(raw, str):
        parts = [p.strip().rstrip("/") for p in raw.split(",") if p.strip()]
    else:
        parts = [str(p).strip().rstrip("/") for p in raw if str(p).strip()]
    dedup: list[str] = []
    for u in parts:
        if u not in dedup:
            dedup.append(u)
    return dedup


def default_vllm_concurrency(urls: list[str], explicit: int = 0) -> int:
    """Chooses client-side ThreadPoolExecutor concurrency across vLLM/SGLang replicas."""
    if explicit and int(explicit) > 0:
        return max(1, int(explicit))
    env_val = os.environ.get("CBARR_VLLM_CONCURRENCY", "").strip()
    if env_val.isdigit() and int(env_val) > 0:
        return max(1, int(env_val))
    n_rep = max(1, len(urls))
    return min(64, max(8, 16 * n_rep))


def compute_entropy_from_top_logprobs(top_lp: dict[str, Any] | None) -> float:
    """Computes strictly finite Shannon entropy (nats) from vLLM/SGLang top-K logprobs.

    Uses exact `-sum_{i<=K} p_i * log(p_i)` over the returned top-K distribution plus a
    conservative tail estimate `-p_rem * min_lp` for the remaining probability mass
    `p_rem = max(0, 1 - sum_i p_i)` so flat distributions are not artificially floored.
    """
    if not isinstance(top_lp, dict) or not top_lp:
        return 0.0
    pairs: list[tuple[float, float]] = []
    for v in top_lp.values():
        try:
            lp = float(v)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(lp):
            continue
        if lp > 0.0:
            lp = 0.0
        p = math.exp(lp)
        if p > 0.0:
            pairs.append((p, lp))
    if not pairs:
        return 0.0
    sum_p = sum(p for p, _ in pairs)
    if sum_p > 1.0:
        scale = 1.0 / sum_p
        h_val = 0.0
        for p, _ in pairs:
            pn = p * scale
            if pn > 0.0:
                h_val -= pn * math.log(pn)
        return h_val if math.isfinite(h_val) else 0.0

    h_val = -sum(p * lp for p, lp in pairs)
    p_rem = max(0.0, 1.0 - sum_p)
    if p_rem > 1e-6:
        min_lp = min(lp for _, lp in pairs)
        # Bound tail log-prob magnitude to avoid extreme outliers while preserving monotonicity.
        tail_surprisal = min(14.0, max(-min_lp, -math.log(max(p_rem, 1e-12))))
        h_val += p_rem * tail_surprisal
    return h_val if math.isfinite(h_val) else 0.0


def wait_for_vllm_pool(
    urls: list[str],
    *,
    timeout_sec: float = 600.0,
    poll_sec: float = 2.0,
    api_key: str = "",
) -> list[str]:
    """Waits until every URL in the vLLM/SGLang pool answers HTTP 200 on `/health` or `/v1/models`."""
    if not urls:
        return []
    deadline = time.monotonic() + float(timeout_sec)
    ready: set[str] = set()
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    while len(ready) < len(urls) and time.monotonic() < deadline:
        for u in urls:
            if u in ready:
                continue
            for path in ("/health", "/v1/models"):
                req = urllib.request.Request(f"{u}{path}", headers=headers, method="GET")
                try:
                    with _urlopen_compat(req, timeout=4.0) as resp:
                        if 200 <= int(resp.status) < 300:
                            ready.add(u)
                            break
                except Exception:
                    continue
        if len(ready) < len(urls):
            time.sleep(poll_sec)
    missing = [u for u in urls if u not in ready]
    if missing:
        raise TimeoutError(
            f"vLLM/SGLang pool did not become ready within {timeout_sec:.0f}s; unreachable: {missing}"
        )
    return list(urls)


class _ThreadSafeTokenizerProxy:
    """Serializes tokenizer calls across ThreadPoolExecutor workers (guards custom Python tokenizers)."""

    def __init__(self, tok: Any, lock: threading.Lock) -> None:
        self._tok = tok
        self._lock = lock

    def encode(self, *args: Any, **kwargs: Any) -> Any:
        with self._lock:
            return self._tok.encode(*args, **kwargs)

    def decode(self, *args: Any, **kwargs: Any) -> Any:
        with self._lock:
            return self._tok.decode(*args, **kwargs)

    def apply_chat_template(self, *args: Any, **kwargs: Any) -> Any:
        with self._lock:
            return self._tok.apply_chat_template(*args, **kwargs)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        with self._lock:
            return self._tok(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._tok, name)


def _load_tokenizer_for_vllm(model_id: str, local_files_only: bool = False) -> Any:
    """Loads HF AutoTokenizer locally using C-BARR's exact trust_remote_code order (zero GPU VRAM)."""
    is_q4 = is_qwen4_model(model_id)
    allow_rc = is_q4 or ("nemotron" in model_id.lower())
    offline_env = os.environ.get("HF_HUB_OFFLINE", "").lower() in ("1", "true", "yes") or (
        os.environ.get("TRANSFORMERS_OFFLINE", "").lower() in ("1", "true", "yes")
    )
    use_local = bool(local_files_only or offline_env)

    def _try_load(local_only: bool) -> Any:
        rc_order = (True, False) if is_q4 else ((False, True) if allow_rc else (False,))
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

    try:
        return _try_load(use_local)
    except Exception:
        if use_local:
            raise
        return _try_load(True)


class CBARRVLLMEngine(CBARRDualModeEngine):
    """Drop-in `CBARRDualModeEngine` subclass backed by local/remote vLLM or SGLang replicas."""

    is_vllm_backend: bool = True

    def __init__(
        self,
        model_id: str,
        base_urls: str | list[str] | tuple[str, ...],
        *,
        temperature: float = 0.0,
        top_p: float = 1.0,
        presence_penalty: float = 0.0,
        sampling_seed: int = 42,
        local_files_only: bool = False,
        stage2_bridge: str = "classic",
        reasoning_effort: str | None = None,
        freeze_smollm3_date: str = "01 November 2026",
        api_key: str = "",
        timeout_sec: float = 600.0,
        top_logprobs: int = 20,
        max_retries: int = 3,
        tokenizer: Any = None,
        served_model_name: str = "",
    ) -> None:
        if stage2_bridge not in ("classic", "solve_first"):
            raise ValueError(f"Unsupported stage2_bridge={stage2_bridge!r}; expected 'classic' or 'solve_first'.")
        norm_effort: str | None = None
        if reasoning_effort is not None and str(reasoning_effort).strip():
            norm_effort = str(reasoning_effort).strip().lower()
            if norm_effort not in QWEN4_VALID_REASONING_EFFORTS:
                raise ValueError(
                    f"Unsupported reasoning_effort={reasoning_effort!r}; expected one of {QWEN4_VALID_REASONING_EFFORTS}."
                )
        urls = parse_vllm_urls(base_urls)
        if not urls:
            raise ValueError("CBARRVLLMEngine requires at least one base URL in base_urls / CBARR_VLLM_URLS.")

        self.model_id = model_id
        self.base_urls = urls
        self.api_key = api_key or os.environ.get("CBARR_VLLM_API_KEY", "") or os.environ.get("OPENAI_API_KEY", "")
        self.timeout_sec = float(timeout_sec)
        self.top_logprobs = max(1, int(top_logprobs))
        self.max_retries = max(1, int(max_retries))
        self.device = "vllm"
        self.dtype = "vllm"
        self.model = None
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.presence_penalty = float(presence_penalty)
        self.sampling_seed = int(sampling_seed)
        self.stage2_bridge = str(stage2_bridge)
        self.reasoning_effort = norm_effort
        low_id = model_id.lower()
        self.is_smollm3 = "smollm3" in low_id
        self.is_nemotron = "nemotron" in low_id
        self.is_qwen4 = is_qwen4_model(model_id)
        self.uses_system_think_toggle = self.is_smollm3 or self.is_nemotron
        self.freeze_smollm3_date = freeze_smollm3_date

        self._tok_lock = threading.Lock()
        raw_tok = tokenizer if tokenizer is not None else _load_tokenizer_for_vllm(model_id, local_files_only=local_files_only)
        self.tok = _ThreadSafeTokenizerProxy(raw_tok, self._tok_lock)

        self.eos_ids = set()
        if getattr(raw_tok, "eos_token_id", None) is not None:
            raw_eos = raw_tok.eos_token_id
            if isinstance(raw_eos, int):
                self.eos_ids.add(raw_eos)
            elif isinstance(raw_eos, (list, tuple)):
                self.eos_ids.update(int(x) for x in raw_eos if x is not None)
        unk_id = getattr(raw_tok, "unk_token_id", None)
        for extra_tok in ("<|im_end|>", "<|endoftext|>", "<|end_of_text|>", "<|eot_id|>", "<SPECIAL_12>", "</s>"):
            tid = raw_tok.convert_tokens_to_ids(extra_tok)
            if isinstance(tid, int) and tid >= 0 and tid != unk_id:
                self.eos_ids.add(tid)

        self._rr_lock = threading.Lock()
        self._rr_idx = 0
        self._extra_fields_supported = True
        self.served_model_name = served_model_name.strip() or self._discover_served_model_name()

    def _next_url(self, offset: int = 0) -> str:
        with self._rr_lock:
            idx = (self._rr_idx + offset) % len(self.base_urls)
            if offset == 0:
                self._rr_idx = (self._rr_idx + 1) % len(self.base_urls)
        return self.base_urls[idx]

    def _discover_served_model_name(self) -> str:
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        for u in self.base_urls:
            req = urllib.request.Request(f"{u}/v1/models", headers=headers, method="GET")
            try:
                with _urlopen_compat(req, timeout=5.0) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                data = body.get("data") or []
                if isinstance(data, list) and data:
                    ids = [str(x.get("id", "")) for x in data if isinstance(x, dict) and x.get("id")]
                    if self.model_id in ids:
                        return self.model_id
                    if ids:
                        return ids[0]
            except Exception:
                continue
        return self.model_id

    def _post_completion(self, payload: dict[str, Any]) -> dict[str, Any]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        last_exc: Exception | None = None
        for attempt in range(self.max_retries):
            url = self._next_url(offset=attempt)
            req_payload = dict(payload)
            if not self._extra_fields_supported:
                for k in ("add_special_tokens", "skip_special_tokens", "spaces_between_special_tokens", "stop_token_ids"):
                    req_payload.pop(k, None)
            data_bytes = json.dumps(req_payload).encode("utf-8")
            req = urllib.request.Request(f"{url}/v1/completions", data=data_bytes, headers=headers, method="POST")
            try:
                with _urlopen_compat(req, timeout=self.timeout_sec) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                err_body = ""
                try:
                    err_body = exc.read().decode("utf-8", errors="replace")[:400]
                except Exception:
                    pass
                # Gracefully degrade optional vLLM parameters on strict servers (logprobs cap / extra fields)
                if exc.code in (400, 422):
                    if "logprobs" in req_payload and int(req_payload.get("logprobs") or 0) > 5 and "logprob" in err_body.lower():
                        self.top_logprobs = 5
                        payload = dict(payload)
                        payload["logprobs"] = 5
                        last_exc = RuntimeError(f"HTTP {exc.code} from {url}: {err_body}")
                        continue
                    if self._extra_fields_supported:
                        self._extra_fields_supported = False
                        last_exc = RuntimeError(f"HTTP {exc.code} from {url}: {err_body}")
                        continue
                last_exc = RuntimeError(f"HTTP {exc.code} from {url}: {err_body}")
                if exc.code in (429, 500, 502, 503, 504) and attempt + 1 < self.max_retries:
                    time.sleep(min(8.0, 0.75 * (2**attempt)))
                    continue
                raise last_exc from exc
            except Exception as exc:
                last_exc = exc
                if attempt + 1 < self.max_retries:
                    time.sleep(min(8.0, 0.75 * (2**attempt)))
                    continue
                raise
        assert last_exc is not None
        raise last_exc

    def _decode_raw(
        self, prompt_str: str, max_new_tokens: int, log_entropies: bool = False
    ) -> dict[str, Any]:
        """Sends pre-rendered prompt to vLLM / SGLang `/v1/completions` with exact C-BARR semantics."""
        t0 = time.perf_counter()
        digest = hashlib.sha256(f"{self.sampling_seed}:{prompt_str}".encode("utf-8")).digest()
        derived_seed = int.from_bytes(digest[:4], "little") & 0x7FFFFFFF

        payload: dict[str, Any] = {
            "model": self.served_model_name,
            "prompt": prompt_str,
            "max_tokens": max(1, int(max_new_tokens)),
            "temperature": float(self.temperature),
            "top_p": float(self.top_p) if self.temperature > 0.0 else 1.0,
            "seed": derived_seed,
            "add_special_tokens": False,
            "skip_special_tokens": False,
            "spaces_between_special_tokens": False,
        }
        if self.eos_ids:
            payload["stop_token_ids"] = sorted(self.eos_ids)
        if self.temperature > 0.0 and self.presence_penalty != 0.0:
            payload["presence_penalty"] = float(self.presence_penalty)
        if log_entropies:
            payload["logprobs"] = self.top_logprobs

        resp = self._post_completion(payload)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        choices = resp.get("choices") or []
        if not choices:
            raise RuntimeError(f"Empty choices returned by vLLM/SGLang server: {resp}")
        ch = choices[0]
        raw_text = str(ch.get("text") or "")
        finish_reason = str(ch.get("finish_reason") or "")
        hit_eos = finish_reason == "stop"

        gen_ids = list(self.tok.encode(raw_text, add_special_tokens=False))
        usage = resp.get("usage") if isinstance(resp.get("usage"), dict) else {}
        completion_toks = int(usage.get("completion_tokens") or len(gen_ids))
        total_gen_tokens = max(len(gen_ids), completion_toks)

        content_len = len(gen_ids)
        while content_len > 0 and gen_ids[content_len - 1] in self.eos_ids:
            content_len -= 1

        step_entropies: list[float] = []
        if log_entropies:
            lp_block = ch.get("logprobs") if isinstance(ch.get("logprobs"), dict) else {}
            top_lps = lp_block.get("top_logprobs") if isinstance(lp_block, dict) else None
            if isinstance(top_lps, list) and top_lps:
                n_steps = min(content_len if content_len > 0 else len(top_lps), len(top_lps))
                for j in range(n_steps):
                    step_entropies.append(compute_entropy_from_top_logprobs(top_lps[j]))

        return {
            "raw_text": raw_text,
            "gen_ids": gen_ids,
            "total_gen_tokens": total_gen_tokens,
            "content_tokens": content_len,
            "hit_eos": hit_eos,
            "step_entropies": step_entropies,
            "latency_ms": latency_ms,
        }
