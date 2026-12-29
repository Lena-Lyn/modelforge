# SPDX-License-Identifier: Apache-2.0
"""Real OpenAI-compatible HTTP evaluator measuring live KL, PPL, needle recall, and throughput.

Works against any serving engine (lumenfold, oMLX, splash, mlx-serve, vLLM, SGLang, llama.cpp).
Requests use a strict allowlist of fields so output length and reasoning remain unbounded.
"""

from __future__ import annotations

import json
import math
import time
import urllib.error
import urllib.request
import uuid
from collections.abc import Callable, Sequence
from typing import Any

_DEFAULT_PROMPTS: tuple[str, ...] = (
    "Explain in three concise sentences why memory bandwidth limits single-stream LLM decoding.",
    'Return ONLY a compact JSON object with keys "ok" (true) and "value" (42). No markdown fences.',
    "Compute (37 * 49) - 183 and reply ONLY with the integer.",
)

_ALLOWED_REQUEST_KEYS: frozenset[str] = frozenset(
    {"model", "messages", "temperature", "seed", "stream", "stream_options", "logprobs", "top_logprobs"}
)


def _normalize_v1(url: str) -> str:
    clean = url.rstrip("/")
    return clean if clean.endswith("/v1") else f"{clean}/v1"


def _post_chat_json(
    base_url: str,
    payload: dict[str, Any],
    *,
    api_key: str | None = None,
    timeout_s: float = 300.0,
) -> tuple[dict[str, Any], float]:
    """Send a non-truncated chat completion request and return ``(response_json, wall_ms)``."""
    extra = set(payload.keys()) - _ALLOWED_REQUEST_KEYS
    if extra:
        raise ValueError(f"Disallowed request keys in live evaluator: {sorted(extra)}")
    url = f"{_normalize_v1(base_url)}/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    wall_ms = (time.perf_counter() - t0) * 1000.0
    return data, wall_ms


def _stream_chat_metrics(
    base_url: str,
    payload: dict[str, Any],
    *,
    api_key: str | None = None,
    timeout_s: float = 300.0,
) -> dict[str, Any]:
    """Stream SSE chat completions to measure real TTFT, decode tok/s, and full text."""
    body = dict(payload)
    extra = set(body.keys()) - _ALLOWED_REQUEST_KEYS
    if extra:
        raise ValueError(f"Disallowed request keys in live evaluator: {sorted(extra)}")
    body["stream"] = True
    body["stream_options"] = {"include_usage": True}

    url = f"{_normalize_v1(base_url)}/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    t0 = time.perf_counter()
    first_sse_ms: float | None = None
    content_parts: list[str] = []
    usage: dict[str, Any] = {}
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            if first_sse_ms is None:
                first_sse_ms = (time.perf_counter() - t0) * 1000.0
            try:
                chunk = json.loads(data_str)
            except json.JSONDecodeError:
                continue
            if chunk.get("usage"):
                usage = chunk["usage"]
            choices = chunk.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                if delta.get("content"):
                    content_parts.append(str(delta["content"]))
    wall_ms = (time.perf_counter() - t0) * 1000.0
    ttft_ms = first_sse_ms if first_sse_ms is not None else wall_ms
    out_tok = int(usage.get("completion_tokens") or 0)
    decode_s = max((wall_ms - ttft_ms) / 1000.0, 1e-6)
    decode_tok_s = (out_tok / decode_s) if out_tok > 1 else 0.0
    return {
        "content": "".join(content_parts),
        "ttft_ms": round(ttft_ms, 2),
        "wall_ms": round(wall_ms, 2),
        "completion_tokens": out_tok,
        "decode_tok_s": round(decode_tok_s, 2),
    }


def _extract_logprob_rows(response_json: dict[str, Any]) -> list[dict[str, float]]:
    """Extract per-token ``{token_str: logprob}`` dicts from an OpenAI response."""
    choices = response_json.get("choices") or []
    if not choices:
        return []
    lp_block = choices[0].get("logprobs") or {}
    content = lp_block.get("content") or []
    rows: list[dict[str, float]] = []
    for item in content:
        dist: dict[str, float] = {}
        top_list = item.get("top_logprobs") or []
        for entry in top_list:
            tok = str(entry.get("token", ""))
            val = float(entry.get("logprob", -100.0))
            if math.isfinite(val):
                dist[tok] = val
        chosen_tok = item.get("token")
        chosen_lp = item.get("logprob")
        if chosen_tok is not None and chosen_lp is not None and math.isfinite(float(chosen_lp)):
            dist.setdefault(str(chosen_tok), float(chosen_lp))
        if dist:
            rows.append(dist)
    return rows


def compute_top_logprob_kl(
    base_tokens: Sequence[dict[str, float]],
    cand_tokens: Sequence[dict[str, float]],
    *,
    floor_logprob: float = -18.0,
) -> dict[str, float]:
    """Compute aligned token-level forward KL ``D_KL(P_base || P_cand)`` over top-logprob sets.

    Both distributions are renormalized on their union support (unobserved tokens assigned
    ``floor_logprob``) so the result is always finite and non-negative.
    """
    n = min(len(base_tokens), len(cand_tokens))
    if n == 0:
        return {"kl_delta": 0.0, "aligned_tokens": 0.0, "top1_agreement": 0.0, "base_nll": 0.0, "cand_nll": 0.0}

    kl_sum = 0.0
    agree = 0
    base_nll_sum = 0.0
    cand_nll_sum = 0.0
    for i in range(n):
        b_dist = base_tokens[i]
        c_dist = cand_tokens[i]
        b_top = max(b_dist.items(), key=lambda kv: kv[1])[0]
        c_top = max(c_dist.items(), key=lambda kv: kv[1])[0]
        if b_top == c_top:
            agree += 1
        support = set(b_dist.keys()) | set(c_dist.keys())
        b_lps = [b_dist.get(tok, floor_logprob) for tok in support]
        c_lps = [c_dist.get(tok, floor_logprob) for tok in support]
        b_max = max(b_lps)
        c_max = max(c_lps)
        b_exps = [math.exp(v - b_max) for v in b_lps]
        c_exps = [math.exp(v - c_max) for v in c_lps]
        b_z = sum(b_exps)
        c_z = sum(c_exps)
        p_b = [e / b_z for e in b_exps]
        p_c = [e / c_z for e in c_exps]
        for pb, pc in zip(p_b, p_c, strict=True):
            if pb > 1e-12:
                kl_sum += pb * math.log(pb / max(pc, 1e-12))
        base_nll_sum += -math.log(max(p_b[list(support).index(b_top)], 1e-12))
        cand_nll_sum += -math.log(max(p_c[list(support).index(b_top)], 1e-12))

    return {
        "kl_delta": round(max(0.0, kl_sum / n), 6),
        "aligned_tokens": float(n),
        "top1_agreement": round(agree / n, 4),
        "base_nll": round(base_nll_sum / n, 6),
        "cand_nll": round(cand_nll_sum / n, 6),
        "perplexity_ratio": round(math.exp((cand_nll_sum - base_nll_sum) / n), 6),
    }


def _make_haystack(approx_tokens: int, seed: int, needle: str) -> str:
    filler = (
        "Systems note: memory bandwidth, cache residency, queue depth, and warp scheduling "
        "determine practical inference latency across heterogeneous accelerator tiers.\n"
    )
    repeats = max(4, approx_tokens // 22)
    mid = max(1, (repeats * 55) // 100)
    lines = [f"[rec {seed + i}] {filler}" for i in range(repeats)]
    lines.insert(mid, f"\nCRITICAL ARCHIVE FACT: The verification token is {needle}.\n")
    return "".join(lines)


def _has_repetition_loop(text: str, n: int = 8, threshold: int = 4) -> bool:
    words = text.split()
    if len(words) < n * threshold:
        return False
    counts: dict[tuple[str, ...], int] = {}
    for i in range(len(words) - n + 1):
        gram = tuple(words[i : i + n])
        counts[gram] = counts.get(gram, 0) + 1
        if counts[gram] >= threshold:
            return True
    return False


def evaluate_http_ab(
    baseline_url: str,
    baseline_model: str,
    cand_url: str,
    cand_model: str,
    *,
    prompts: Sequence[str] = _DEFAULT_PROMPTS,
    needle_ctx: int = 4096,
    needle_cases: int = 2,
    api_key: str | None = None,
    top_logprobs: int = 20,
    timeout_s: float = 300.0,
) -> dict[str, Any]:
    """Run live A/B comparison across two OpenAI-compatible serving endpoints."""
    base_ttfts: list[float] = []
    cand_ttfts: list[float] = []
    base_decs: list[float] = []
    cand_decs: list[float] = []
    base_lps_all: list[dict[str, float]] = []
    cand_lps_all: list[dict[str, float]] = []
    loops = 0
    logprobs_supported = True

    for prompt in prompts:
        base_stream = _stream_chat_metrics(
            baseline_url,
            {"model": baseline_model, "temperature": 0.0, "seed": 42, "messages": [{"role": "user", "content": prompt}]},
            api_key=api_key,
            timeout_s=timeout_s,
        )
        cand_stream = _stream_chat_metrics(
            cand_url,
            {"model": cand_model, "temperature": 0.0, "seed": 42, "messages": [{"role": "user", "content": prompt}]},
            api_key=api_key,
            timeout_s=timeout_s,
        )
        base_ttfts.append(base_stream["ttft_ms"])
        cand_ttfts.append(cand_stream["ttft_ms"])
        if base_stream["decode_tok_s"] > 0:
            base_decs.append(base_stream["decode_tok_s"])
        if cand_stream["decode_tok_s"] > 0:
            cand_decs.append(cand_stream["decode_tok_s"])
        if _has_repetition_loop(cand_stream["content"]):
            loops += 1

        if logprobs_supported:
            try:
                b_lp, _ = _post_chat_json(
                    baseline_url,
                    {
                        "model": baseline_model,
                        "temperature": 0.0,
                        "seed": 42,
                        "logprobs": True,
                        "top_logprobs": top_logprobs,
                        "messages": [{"role": "user", "content": prompt}],
                    },
                    api_key=api_key,
                    timeout_s=timeout_s,
                )
                c_lp, _ = _post_chat_json(
                    cand_url,
                    {
                        "model": cand_model,
                        "temperature": 0.0,
                        "seed": 42,
                        "logprobs": True,
                        "top_logprobs": top_logprobs,
                        "messages": [{"role": "user", "content": prompt}],
                    },
                    api_key=api_key,
                    timeout_s=timeout_s,
                )
                base_lps_all.extend(_extract_logprob_rows(b_lp))
                cand_lps_all.extend(_extract_logprob_rows(c_lp))
            except (urllib.error.HTTPError, urllib.error.URLError, ValueError):
                logprobs_supported = False

    # Randomized-nonce needle recall check against candidate endpoint.
    hits = 0
    for idx in range(needle_cases):
        nonce = f"MFV-{uuid.uuid4().hex[:8].upper()}"
        hay = _make_haystack(needle_ctx, seed=1000 + idx * 97, needle=nonce)
        r = _stream_chat_metrics(
            cand_url,
            {
                "model": cand_model,
                "temperature": 0.0,
                "seed": 7,
                "messages": [{
                    "role": "user",
                    "content": f"{hay}\n\nWhat is the exact verification token in the CRITICAL ARCHIVE FACT above? Reply ONLY with the token.",
                }],
            },
            api_key=api_key,
            timeout_s=timeout_s,
        )
        if nonce in r["content"]:
            hits += 1

    # Deterministic math & JSON validity checks.
    math_r = _stream_chat_metrics(
        cand_url,
        {
            "model": cand_model,
            "temperature": 0.0,
            "seed": 1,
            "messages": [{"role": "user", "content": "Compute (37 * 49) - 183 and reply ONLY with the integer."}],
        },
        api_key=api_key,
        timeout_s=timeout_s,
    )
    json_r = _stream_chat_metrics(
        cand_url,
        {
            "model": cand_model,
            "temperature": 0.0,
            "seed": 2,
            "messages": [{"role": "user", "content": 'Return ONLY valid JSON: {"ok": true, "value": 42}. No fences.'}],
        },
        api_key=api_key,
        timeout_s=timeout_s,
    )
    json_ok = False
    try:
        raw_j = json_r["content"].strip()
        if raw_j.startswith("```"):
            parts = raw_j.splitlines()
            if parts and parts[0].startswith("```"):
                parts = parts[1:]
            if parts and parts[-1].strip() == "```":
                parts = parts[:-1]
            raw_j = "\n".join(parts).strip()
        parsed_j = json.loads(raw_j)
        json_ok = isinstance(parsed_j, dict) and parsed_j.get("ok") is True
    except Exception:
        json_ok = False

    kl_info = compute_top_logprob_kl(base_lps_all, cand_lps_all) if (base_lps_all and cand_lps_all) else {}
    base_dec_mean = sum(base_decs) / len(base_decs) if base_decs else 0.0
    cand_dec_mean = sum(cand_decs) / len(cand_decs) if cand_decs else 0.0
    speedup_x = (cand_dec_mean / base_dec_mean) if base_dec_mean > 0 else 1.0

    metrics: dict[str, Any] = {
        "verification_mode": "live_measured",
        "needle_recall": round(hits / max(1, needle_cases), 4),
        "math_retention": 1.0 if "1630" in math_r["content"] else 0.0,
        "tool_retention": 1.0 if json_ok else 0.0,
        "repetition_loops": float(loops),
        "base_ttft_ms": round(sum(base_ttfts) / max(1, len(base_ttfts)), 2),
        "cand_ttft_ms": round(sum(cand_ttfts) / max(1, len(cand_ttfts)), 2),
        "base_decode_tok_s": round(base_dec_mean, 2),
        "decode_tok_s": round(cand_dec_mean, 2),
        "speedup_x": round(speedup_x, 4),
        "logprobs_measured": float(bool(kl_info)),
    }
    if kl_info:
        metrics["kl_delta"] = kl_info["kl_delta"]
        metrics["perplexity_ratio"] = kl_info["perplexity_ratio"]
        metrics["top1_agreement"] = kl_info["top1_agreement"]
        metrics["aligned_tokens"] = kl_info["aligned_tokens"]
    return metrics


def build_http_evaluator(
    *,
    baseline_url: str,
    baseline_model: str,
    cand_url: str,
    cand_model: str,
    prompts: Sequence[str] = _DEFAULT_PROMPTS,
    needle_ctx: int = 4096,
    needle_cases: int = 2,
    api_key: str | None = None,
) -> Callable[[dict[str, Any]], dict[str, float]]:
    """Build a forge-compatible evaluator callback backed by live HTTP A/B measurement."""
    cached: dict[str, float] | None = None

    def _eval(_config: dict[str, Any]) -> dict[str, float]:
        nonlocal cached
        if cached is None:
            raw = evaluate_http_ab(
                baseline_url,
                baseline_model,
                cand_url,
                cand_model,
                prompts=prompts,
                needle_ctx=needle_ctx,
                needle_cases=needle_cases,
                api_key=api_key,
            )
            cached = {k: float(v) for k, v in raw.items() if isinstance(v, (int, float))}
        return dict(cached)

    return _eval
