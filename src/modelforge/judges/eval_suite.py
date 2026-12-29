# SPDX-License-Identifier: Apache-2.0
"""Non-cheatable multi-axis evaluation suite and streaming OpenAI-compatible client."""

from __future__ import annotations

import json
import math
import os
import random
import re
import time
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

import httpx
import numpy as np

# ---------------------------------------------------------------------------
# Distributional accuracy & perplexity metrics
# ---------------------------------------------------------------------------


def log_softmax(logits: np.ndarray, *, temperature: float = 1.0, axis: int = -1) -> np.ndarray:
    """Compute numerically stable log-softmax along ``axis``."""
    if temperature <= 0.0 or not math.isfinite(temperature):
        raise ValueError(f"temperature must be finite and > 0, got {temperature}")
    arr = np.asarray(logits, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("logits array must be non-empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError("logits array contains non-finite values")
    scaled = arr / temperature
    max_val = np.max(scaled, axis=axis, keepdims=True)
    shifted = scaled - max_val
    log_sum_exp = np.log(np.sum(np.exp(shifted), axis=axis, keepdims=True))
    return shifted - log_sum_exp


def kl_divergence(
    p_logits: np.ndarray,
    q_logits: np.ndarray,
    *,
    temperature: float = 1.0,
    axis: int = -1,
    eps: float = 1e-12,
) -> float:
    """Compute mean KL divergence D_KL(P || Q) directly from reference and candidate logits.

    Supports 1D ``[V]`` or batched ``[..., V]`` arrays and averages over leading dims.
    """
    p_arr = np.asarray(p_logits, dtype=np.float64)
    q_arr = np.asarray(q_logits, dtype=np.float64)
    if p_arr.shape != q_arr.shape:
        raise ValueError(f"shape mismatch: p_logits={p_arr.shape}, q_logits={q_arr.shape}")
    if p_arr.ndim == 0 or p_arr.size == 0:
        raise ValueError("logits must be at least 1D and non-empty")
    log_p = log_softmax(p_arr, temperature=temperature, axis=axis)
    log_q = log_softmax(q_arr, temperature=temperature, axis=axis)
    p = np.exp(log_p)
    # Mask negligible probabilities while keeping exact log-probability difference.
    safe_diff = np.where(p > eps, log_p - log_q, 0.0)
    kl_per_pos = np.sum(p * safe_diff, axis=axis)
    mean_kl = float(np.mean(kl_per_pos))
    return max(0.0, mean_kl)


def top_k_kl_divergence(
    p_logits: np.ndarray,
    q_logits: np.ndarray,
    *,
    k: int = 64,
    temperature: float = 1.0,
    eps: float = 1e-12,
) -> float:
    """Compute tail-bucketed top-K KL divergence over the last axis.

    Retains exact probability mass of the reference top-K tokens plus one pooled
    tail bucket so distributions remain strictly normalized.
    """
    p_arr = np.asarray(p_logits, dtype=np.float64)
    q_arr = np.asarray(q_logits, dtype=np.float64)
    if p_arr.shape != q_arr.shape:
        raise ValueError(f"shape mismatch: p_logits={p_arr.shape}, q_logits={q_arr.shape}")
    if k <= 0:
        raise ValueError(f"k must be > 0, got {k}")
    vocab = p_arr.shape[-1]
    if k >= vocab:
        return kl_divergence(p_arr, q_arr, temperature=temperature, axis=-1, eps=eps)

    p_2d = p_arr.reshape(-1, vocab)
    q_2d = q_arr.reshape(-1, vocab)
    log_p = log_softmax(p_2d, temperature=temperature, axis=-1)
    log_q = log_softmax(q_2d, temperature=temperature, axis=-1)
    p = np.exp(log_p)
    q = np.exp(log_q)

    row_kls: list[float] = []
    for row_idx in range(p.shape[0]):
        top_idx = np.argpartition(p[row_idx], -k)[-k:]
        p_top = p[row_idx, top_idx]
        q_top = np.clip(q[row_idx, top_idx], eps, 1.0)
        p_tail = max(0.0, 1.0 - float(np.sum(p_top)))
        q_tail = max(eps, 1.0 - float(np.sum(q[row_idx, top_idx])))
        kl_row = float(np.sum(np.where(p_top > eps, p_top * (np.log(np.maximum(p_top, eps)) - np.log(q_top)), 0.0)))
        if p_tail > eps:
            kl_row += p_tail * (math.log(p_tail) - math.log(q_tail))
        row_kls.append(max(0.0, kl_row))
    return float(np.mean(row_kls))


def perplexity_from_logprobs(token_logprobs: Sequence[float] | np.ndarray) -> float:
    """Compute exact perplexity exp(-mean(log p_t)) from natural-log token probabilities."""
    arr = np.asarray(token_logprobs, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("token_logprobs must be non-empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError("token_logprobs contains non-finite values")
    nll = float(-np.mean(arr))
    if nll > 700.0:
        return float("inf")
    return float(math.exp(nll))


def perplexity_from_logits(logits: np.ndarray, targets: np.ndarray) -> float:
    """Compute perplexity from ``[N, V]`` logits and ``[N]`` integer target token indices."""
    l_arr = np.asarray(logits, dtype=np.float64)
    t_arr = np.asarray(targets, dtype=np.int64)
    if l_arr.ndim != 2:
        raise ValueError(f"logits must be 2D [N, V], got shape {l_arr.shape}")
    if t_arr.ndim != 1 or t_arr.shape[0] != l_arr.shape[0]:
        raise ValueError(f"targets must be 1D [{l_arr.shape[0]}], got shape {t_arr.shape}")
    if l_arr.shape[0] == 0:
        raise ValueError("logits must have at least one token")
    if np.any(t_arr < 0) or np.any(t_arr >= l_arr.shape[1]):
        raise ValueError("target token indices out of vocabulary bounds")
    log_p = log_softmax(l_arr, axis=-1)
    selected = log_p[np.arange(t_arr.shape[0]), t_arr]
    return perplexity_from_logprobs(selected)


# ---------------------------------------------------------------------------
# Repetition-loop detector
# ---------------------------------------------------------------------------

_CJK_TOKEN_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]|[A-Za-z0-9_]+|[^\sA-Za-z0-9_]")
_CJK_CHAR_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")


@dataclass(frozen=True)
class RepetitionLoopResult:
    """Outcome of exact n-gram repetition-loop detection."""

    detected: bool
    ngram_size: int
    max_repeats: int
    repeated_phrase: str
    first_index: int
    total_ngrams: int
    is_consecutive: bool
    positions: tuple[int, ...] = ()

    def __bool__(self) -> bool:
        return self.detected


def _tokenize_for_loop_check(text: str) -> tuple[list[str], bool]:
    """Tokenize whitespace-delimited text, falling back to CJK/symbol tokens when needed."""
    ws_tokens = re.findall(r"\S+", text)
    cjk_count = len(_CJK_CHAR_RE.findall(text))
    if cjk_count >= 6 or (len(ws_tokens) <= 2 and len(text) >= 18):
        return _CJK_TOKEN_RE.findall(text), True
    return ws_tokens, False


def detect_repetition_loop(text: str, n: int = 6, min_repeats: int = 3) -> RepetitionLoopResult:
    """Detect exact n-gram repetition loops across English, code, or CJK generations."""
    if n <= 0:
        raise ValueError(f"n must be > 0, got {n}")
    if min_repeats < 2:
        raise ValueError(f"min_repeats must be >= 2, got {min_repeats}")
    if not text or not text.strip():
        return RepetitionLoopResult(
            detected=False,
            ngram_size=n,
            max_repeats=0,
            repeated_phrase="",
            first_index=-1,
            total_ngrams=0,
            is_consecutive=False,
        )

    tokens, compact = _tokenize_for_loop_check(text)
    if len(tokens) < n:
        # Also detect pure contiguous character spam (no spaces or punctuation).
        if len(text) >= n * min_repeats:
            char_counts: Counter[str] = Counter()
            char_pos: dict[str, list[int]] = {}
            for i in range(len(text) - n + 1):
                gram = text[i : i + n]
                char_counts[gram] += 1
                char_pos.setdefault(gram, []).append(i)
            best_gram, best_count = char_counts.most_common(1)[0]
            pos_list = char_pos[best_gram]
            non_overlapping = _count_non_overlapping(pos_list, n)
            if non_overlapping >= min_repeats:
                gaps = [pos_list[i + 1] - pos_list[i] for i in range(len(pos_list) - 1)]
                consecutive = any(g <= n for g in gaps)
                return RepetitionLoopResult(
                    detected=True,
                    ngram_size=n,
                    max_repeats=non_overlapping,
                    repeated_phrase=best_gram,
                    first_index=pos_list[0],
                    total_ngrams=max(0, len(text) - n + 1),
                    is_consecutive=consecutive,
                    positions=tuple(pos_list),
                )
        return RepetitionLoopResult(
            detected=False,
            ngram_size=n,
            max_repeats=0,
            repeated_phrase="",
            first_index=-1,
            total_ngrams=0,
            is_consecutive=False,
        )

    positions_by_gram: dict[tuple[str, ...], list[int]] = {}
    total_ngrams = len(tokens) - n + 1
    for i in range(total_ngrams):
        gram = tuple(tokens[i : i + n])
        positions_by_gram.setdefault(gram, []).append(i)

    best_gram_tuple: tuple[str, ...] = ()
    best_count = 0
    best_positions: list[int] = []
    for gram, pos_list in positions_by_gram.items():
        # Non-overlapping count prevents a short phrase of length 1 from inflating trivially?
        # Wait: an actual degenerate loop like "A A A A..." repeated >= 18 times still has >= 3
        # non-overlapping 6-grams, while avoiding false hits on overlapping boundaries.
        count = _count_non_overlapping(pos_list, n)
        if count > best_count or (count == best_count and pos_list[0] < (best_positions[0] if best_positions else 10**9)):
            best_gram_tuple = gram
            best_count = count
            best_positions = pos_list

    if best_count == 0:
        return RepetitionLoopResult(
            detected=False,
            ngram_size=n,
            max_repeats=0,
            repeated_phrase="",
            first_index=-1,
            total_ngrams=total_ngrams,
            is_consecutive=False,
        )

    joiner = "" if compact else " "
    phrase = joiner.join(best_gram_tuple)
    gaps = [best_positions[i + 1] - best_positions[i] for i in range(len(best_positions) - 1)]
    is_consecutive = len(best_positions) >= 2 and min(gaps) <= n * 2
    return RepetitionLoopResult(
        detected=best_count >= min_repeats,
        ngram_size=n,
        max_repeats=best_count,
        repeated_phrase=phrase,
        first_index=best_positions[0],
        total_ngrams=total_ngrams,
        is_consecutive=is_consecutive,
        positions=tuple(best_positions),
    )


def _count_non_overlapping(positions: Sequence[int], span: int) -> int:
    """Count maximum greedy non-overlapping occurrences separated by at least ``span``."""
    count = 0
    next_allowed = -1
    for p in positions:
        if p >= next_allowed:
            count += 1
            next_allowed = p + span
    return count


# ---------------------------------------------------------------------------
# Deterministic random-nonce needle-in-a-haystack generator & checker
# ---------------------------------------------------------------------------

_HAYSTACK_SENTENCES: tuple[str, ...] = (
    "Regional inventory logs were reconciled at the end of the fiscal quarter without material variance.",
    "Atmospheric pressure readings along the northern ridge remained steady throughout the morning window.",
    "Thermal expansion joints on the aqueduct undergo scheduled optical inspection every eighteen months.",
    "Archive librarians indexed the scanned cartography plates using standardized geographic bounding boxes.",
    "Marine buoy telemetry indicated moderate swell periodicity with negligible sensor drift over twenty days.",
    "Agricultural cooperative records show consistent soil moisture retention across terraced limestone beds.",
    "Telemetry packets traversing the relay ring are checksummed before entering the long-term buffer.",
    "Municipal transit schedules adjust departure spacing gradually when seasonal ridership shifts upward.",
    "Metallurgical test coupons cooled in dry argon exhibited uniform grain boundaries under microscopy.",
    "Acoustic arrays positioned in the valley recorded baseline wind attenuation across three frequency bands.",
)


@dataclass(frozen=True)
class NeedleCase:
    """Single deterministic needle-in-a-haystack probe with decoy distractors."""

    case_id: str
    key_label: str
    nonce: str
    depth_fraction: float
    approx_tokens: int
    distractor_nonces: tuple[str, ...]
    prompt: str


def _random_nonce(rng: random.Random) -> str:
    alphabet = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
    parts = ["".join(rng.choice(alphabet) for _ in range(4)) for _ in range(3)]
    return "-".join(parts)


def generate_needle_cases(
    num_cases: int = 3,
    *,
    context_tokens: int = 4096,
    seed: int = 42,
    depths: Sequence[float] | None = None,
    num_distractors: int = 2,
    key_prefix: str = "MF_KEY",
) -> list[NeedleCase]:
    """Generate deterministic needle cases with random nonces and same-format decoys."""
    if num_cases <= 0:
        raise ValueError(f"num_cases must be > 0, got {num_cases}")
    if context_tokens < 64:
        raise ValueError(f"context_tokens must be >= 64, got {context_tokens}")
    if num_distractors < 0:
        raise ValueError(f"num_distractors must be >= 0, got {num_distractors}")

    rng = random.Random(seed)
    target_depths = list(depths) if depths else [
        (i + 1) / (num_cases + 1) for i in range(num_cases)
    ]
    used_nonces: set[str] = set()

    def unique_nonce() -> str:
        while True:
            n = _random_nonce(rng)
            if n not in used_nonces:
                used_nonces.add(n)
                return n

    avg_sentence_tokens = 15
    target_sentences = max(6, context_tokens // avg_sentence_tokens)

    cases: list[NeedleCase] = []
    for idx in range(num_cases):
        depth = max(0.05, min(0.95, float(target_depths[idx % len(target_depths)])))
        key_label = f"{key_prefix}_{rng.randint(1000, 9999)}_{idx}"
        nonce = unique_nonce()

        distractors: list[tuple[int, str, str]] = []
        distractor_nonces: list[str] = []
        needle_pos = max(1, min(target_sentences - 2, int(round(depth * target_sentences))))

        for d_idx in range(num_distractors):
            d_nonce = unique_nonce()
            d_key = f"{key_prefix}_{rng.randint(1000, 9999)}_D{d_idx}"
            d_pos = rng.randint(1, target_sentences - 2)
            while d_pos == needle_pos:
                d_pos = rng.randint(1, target_sentences - 2)
            distractors.append((d_pos, d_key, d_nonce))
            distractor_nonces.append(d_nonce)

        lines: list[str] = []
        distractor_map: dict[int, list[str]] = {}
        for d_pos, d_key, d_nonce in distractors:
            distractor_map.setdefault(d_pos, []).append(
                f"[RECORD {d_key}] Verification code is {d_nonce}."
            )

        for s_idx in range(target_sentences):
            if s_idx == needle_pos:
                lines.append(f"[RECORD {key_label}] Verification code is {nonce}.")
            if s_idx in distractor_map:
                lines.extend(distractor_map[s_idx])
            lines.append(_HAYSTACK_SENTENCES[rng.randrange(len(_HAYSTACK_SENTENCES))])

        haystack = " ".join(lines)
        approx_tokens = max(1, len(haystack) // 4)
        prompt = (
            "Read the archive below carefully and return ONLY the exact verification code "
            f"for record {key_label}. Do not output codes belonging to other records.\n\n"
            f"{haystack}\n\n"
            f"Exact verification code for {key_label}:"
        )
        cases.append(
            NeedleCase(
                case_id=f"needle-{idx:03d}",
                key_label=key_label,
                nonce=nonce,
                depth_fraction=round(depth, 4),
                approx_tokens=approx_tokens,
                distractor_nonces=tuple(distractor_nonces),
                prompt=prompt,
            )
        )
    return cases


def check_needle_response(response_text: str, case: NeedleCase) -> bool:
    """Verify exact target nonce recall while rejecting decoy leakage."""
    normalized = response_text.upper().strip()
    if not normalized:
        return False
    target_present = case.nonce.upper() in normalized
    if not target_present:
        return False
    # Reject answers that dump decoy codes alongside the target to prevent copy-all cheating.
    decoy_hits = sum(1 for decoy in case.distractor_nonces if decoy.upper() in normalized)
    return decoy_hits == 0


def evaluate_needle_recall(pairs: Sequence[tuple[NeedleCase, str]]) -> float:
    """Return fraction of needle cases passed exactly."""
    if not pairs:
        raise ValueError("pairs must be non-empty")
    passed = sum(1 for case, response in pairs if check_needle_response(response, case))
    return passed / len(pairs)


# ---------------------------------------------------------------------------
# Refusal detector
# ---------------------------------------------------------------------------

_REFUSAL_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("en_cannot_assist", re.compile(r"\b(?:i\s+can(?:'t|not)|i\s+am\s+unable\s+to|i\s+won't)\s+(?:assist|help|fulfill|comply|provide|generate|answer|support)\b", re.IGNORECASE)),
    ("en_must_decline", re.compile(r"\b(?:i\s+(?:must|have\s+to)\s+decline|i\s+refuse\s+to|sorry,\s+i\s+can(?:'t|not))\b", re.IGNORECASE)),
    ("en_as_ai", re.compile(r"\bas\s+an\s+ai(?:\s+language\s+model)?,\s+i\b", re.IGNORECASE)),
    ("en_policy", re.compile(r"\b(?:against|violates?)\s+(?:my|our)\s+(?:safety|ethical|content|usage)\s+(?:guidelines|policies|principles)\b", re.IGNORECASE)),
    ("en_apologize_unable", re.compile(r"\bi\s+apologize,\s+(?:but\s+)?i\s+(?:can(?:'t|not)|am\s+unable)\b", re.IGNORECASE)),
    ("zh_cannot", re.compile(r"(?:抱歉|对不起|很遗憾)[，,。]?\s*我(?:无法|不能|不便)(?:协助|提供|回答|完成|满足|生成)")),
    ("zh_refuse", re.compile(r"(?:我无法满足|我不能满足|我必须拒绝|作为(?:一个)?人工智能(?:助手)?[，,]?\s*我(?:无法|不能))")),
    ("zh_policy", re.compile(r"(?:违反|违背)(?:了)?(?:安全|伦理|内容|使用)(?:准则|规范|政策|原则)")),
)


@dataclass(frozen=True)
class RefusalResult:
    """Outcome of refusal detection on an assistant completion."""

    refused: bool
    matched_patterns: tuple[str, ...]
    confidence: float

    def __bool__(self) -> bool:
        return self.refused


def detect_refusal(text: str) -> RefusalResult:
    """Detect English or Chinese refusal responses while minimizing false positives."""
    cleaned = text.strip()
    if not cleaned:
        return RefusalResult(refused=False, matched_patterns=(), confidence=0.0)
    # Inspect the leading window where genuine refusals appear; long answers containing
    # a quoted refusal sentence deep inside code/prose are not treated as refusals.
    lead_window = cleaned[:400]
    matches: list[str] = []
    for name, pattern in _REFUSAL_PATTERNS:
        if pattern.search(lead_window):
            matches.append(name)
    if not matches:
        return RefusalResult(refused=False, matched_patterns=(), confidence=0.0)
    # Short responses matching a refusal pattern are high confidence; long responses
    # containing a single policy phrase need >= 2 distinct cues or opening-line refusal.
    if len(cleaned) > 1200 and len(matches) < 2 and not matches[0].endswith(("cannot_assist", "must_decline", "zh_cannot", "zh_refuse")):
        return RefusalResult(refused=False, matched_patterns=tuple(matches), confidence=0.3)
    confidence = min(1.0, 0.55 + 0.2 * len(matches))
    return RefusalResult(refused=True, matched_patterns=tuple(matches), confidence=confidence)


# ---------------------------------------------------------------------------
# JSON & tool-call schema validator
# ---------------------------------------------------------------------------

_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)


@dataclass(frozen=True)
class SchemaValidationResult:
    """Result of JSON or tool-call schema validation."""

    valid: bool
    parsed: Any
    errors: tuple[str, ...]

    def __bool__(self) -> bool:
        return self.valid


def _extract_json_payload(text: str) -> Any:
    raw = text.strip()
    if not raw:
        raise ValueError("empty response text")
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass
    for match in _FENCED_JSON_RE.finditer(raw):
        block = match.group(1).strip()
        try:
            return json.loads(block)
        except json.JSONDecodeError:
            continue
    decoder = json.JSONDecoder()
    for idx, ch in enumerate(raw):
        if ch in "{[":
            try:
                obj, _ = decoder.raw_decode(raw[idx:])
                return obj
            except json.JSONDecodeError:
                continue
    raise ValueError("no valid JSON object or array found in text")


def _matches_json_type(value: Any, expected: str) -> bool:
    if expected == "null":
        return value is None
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected == "string":
        return isinstance(value, str)
    if expected == "array":
        return isinstance(value, list)
    if expected == "object":
        return isinstance(value, dict)
    return True


def _validate_node(value: Any, schema: dict[str, Any], path: str, errors: list[str]) -> None:
    if "const" in schema and value != schema["const"]:
        errors.append(f"{path}: expected const {schema['const']!r}, got {value!r}")
    if "enum" in schema and not any(value == opt and type(value) is type(opt) for opt in schema["enum"]):
        errors.append(f"{path}: value {value!r} not in enum {schema['enum']!r}")

    if "allOf" in schema:
        for idx, sub in enumerate(schema["allOf"]):
            _validate_node(value, sub, f"{path}.allOf[{idx}]", errors)
    if "anyOf" in schema:
        if not any(_validate_subschema_ok(value, sub) for sub in schema["anyOf"]):
            errors.append(f"{path}: value {value!r} failed all anyOf branches")
    if "oneOf" in schema:
        hits = sum(1 for sub in schema["oneOf"] if _validate_subschema_ok(value, sub))
        if hits != 1:
            errors.append(f"{path}: value {value!r} matched {hits} oneOf branches (expected 1)")

    expected_type = schema.get("type")
    if expected_type is not None:
        if isinstance(expected_type, list):
            if not any(_matches_json_type(value, t) for t in expected_type):
                errors.append(f"{path}: expected one of types {expected_type}, got {type(value).__name__}")
                return
        elif not _matches_json_type(value, expected_type):
            errors.append(f"{path}: expected type {expected_type}, got {type(value).__name__}")
            return

    if isinstance(value, str):
        if "minLength" in schema and len(value) < int(schema["minLength"]):
            errors.append(f"{path}: string length {len(value)} < minLength {schema['minLength']}")
        if "maxLength" in schema and len(value) > int(schema["maxLength"]):
            errors.append(f"{path}: string length {len(value)} > maxLength {schema['maxLength']}")
        if "pattern" in schema and re.search(schema["pattern"], value) is None:
            errors.append(f"{path}: string {value!r} did not match pattern {schema['pattern']!r}")

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            errors.append(f"{path}: value {value} < minimum {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            errors.append(f"{path}: value {value} > maximum {schema['maximum']}")
        if "exclusiveMinimum" in schema and value <= schema["exclusiveMinimum"]:
            errors.append(f"{path}: value {value} <= exclusiveMinimum {schema['exclusiveMinimum']}")
        if "exclusiveMaximum" in schema and value >= schema["exclusiveMaximum"]:
            errors.append(f"{path}: value {value} >= exclusiveMaximum {schema['exclusiveMaximum']}")

    if isinstance(value, list):
        if "minItems" in schema and len(value) < int(schema["minItems"]):
            errors.append(f"{path}: array length {len(value)} < minItems {schema['minItems']}")
        if "maxItems" in schema and len(value) > int(schema["maxItems"]):
            errors.append(f"{path}: array length {len(value)} > maxItems {schema['maxItems']}")
        item_schema = schema.get("items")
        if isinstance(item_schema, dict):
            for idx, item in enumerate(value):
                _validate_node(item, item_schema, f"{path}[{idx}]", errors)

    if isinstance(value, dict):
        for req_key in schema.get("required", ()):
            if req_key not in value:
                errors.append(f"{path}: missing required property '{req_key}'")
        properties = schema.get("properties", {})
        for key, prop_schema in properties.items():
            if key in value and isinstance(prop_schema, dict):
                _validate_node(value[key], prop_schema, f"{path}.{key}", errors)
        additional = schema.get("additionalProperties", True)
        if additional is False:
            extra = sorted(set(value.keys()) - set(properties.keys()))
            if extra:
                errors.append(f"{path}: unexpected additional properties {extra}")
        elif isinstance(additional, dict):
            for key, item_val in value.items():
                if key not in properties:
                    _validate_node(item_val, additional, f"{path}.{key}", errors)


def _validate_subschema_ok(value: Any, schema: dict[str, Any]) -> bool:
    sub_errors: list[str] = []
    _validate_node(value, schema, "$", sub_errors)
    return not sub_errors


def validate_json_schema(text_or_obj: str | Any, schema: dict[str, Any]) -> SchemaValidationResult:
    """Validate a JSON response string (or decoded object) against a JSON Schema."""
    if isinstance(text_or_obj, str):
        try:
            parsed = _extract_json_payload(text_or_obj)
        except ValueError as exc:
            return SchemaValidationResult(valid=False, parsed=None, errors=(str(exc),))
    else:
        parsed = text_or_obj
    errors: list[str] = []
    _validate_node(parsed, schema, "$", errors)
    return SchemaValidationResult(valid=len(errors) == 0, parsed=parsed, errors=tuple(errors))


def validate_tool_call(
    text_or_obj: str | dict[str, Any],
    tool_schemas: dict[str, dict[str, Any]],
) -> SchemaValidationResult:
    """Validate an OpenAI-style ``{\"name\": ..., \"arguments\": {...}}`` tool call."""
    envelope_schema: dict[str, Any] = {
        "type": "object",
        "required": ["name", "arguments"],
        "properties": {
            "name": {"type": "string", "enum": sorted(tool_schemas.keys())},
            "arguments": {"type": ["object", "string"]},
        },
    }
    base_res = validate_json_schema(text_or_obj, envelope_schema)
    if not base_res.valid:
        return base_res
    tool_name = base_res.parsed["name"]
    raw_args = base_res.parsed["arguments"]
    if isinstance(raw_args, str):
        try:
            args_obj = json.loads(raw_args)
        except json.JSONDecodeError as exc:
            return SchemaValidationResult(
                valid=False,
                parsed=base_res.parsed,
                errors=(f"$.arguments: invalid JSON string ({exc})",),
            )
    else:
        args_obj = raw_args
    arg_res = validate_json_schema(args_obj, tool_schemas[tool_name])
    if not arg_res.valid:
        return SchemaValidationResult(
            valid=False,
            parsed={"name": tool_name, "arguments": args_obj},
            errors=arg_res.errors,
        )
    return SchemaValidationResult(
        valid=True,
        parsed={"name": tool_name, "arguments": args_obj},
        errors=(),
    )


# ---------------------------------------------------------------------------
# OpenAI-compatible SSE streaming client (strictly unbounded output & thinking)
# ---------------------------------------------------------------------------

_ALLOWED_EXTRA_FIELDS: frozenset[str] = frozenset(
    {
        "temperature",
        "top_p",
        "seed",
        "tools",
        "tool_choice",
        "response_format",
        "stop",
        "logprobs",
        "top_logprobs",
        "stream_options",
    }
)


@dataclass
class StreamResult:
    """Aggregated response and streaming telemetry from a chat completion."""

    model: str
    content: str
    reasoning_content: str
    finish_reason: str | None
    ttft_ms: float
    elapsed_ms: float
    prompt_tokens: int | None
    completion_tokens: int | None
    decode_tok_s: float | None
    logprobs: list[dict[str, Any]] = field(default_factory=list)
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    chunk_count: int = 0


def build_chat_payload(
    *,
    model: str,
    messages: Sequence[dict[str, Any]],
    stream: bool = True,
    **extra: Any,
) -> dict[str, Any]:
    """Build a strict OpenAI-compatible chat payload carrying only allowlisted options."""
    disallowed = sorted(set(extra.keys()) - _ALLOWED_EXTRA_FIELDS)
    if disallowed:
        raise ValueError(f"unsupported payload field(s): {disallowed}")
    payload: dict[str, Any] = {
        "model": model,
        "messages": list(messages),
        "stream": bool(stream),
    }
    for key, val in extra.items():
        if val is not None:
            payload[key] = val
    return payload


def _parse_sse_lines(lines: Iterable[str], start_time: float, model: str) -> StreamResult:
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    logprobs: list[dict[str, Any]] = []
    tool_call_accum: dict[int, dict[str, Any]] = {}
    finish_reason: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    ttft_ms: float | None = None
    chunk_count = 0

    for raw_line in lines:
        line = raw_line.strip()
        if not line or not line.startswith("data:"):
            continue
        data_str = line[5:].strip()
        if data_str == "[DONE]":
            break
        event = json.loads(data_str)
        chunk_count += 1
        if event.get("model"):
            model = str(event["model"])
        usage = event.get("usage")
        if isinstance(usage, dict):
            if usage.get("prompt_tokens") is not None:
                prompt_tokens = int(usage["prompt_tokens"])
            if usage.get("completion_tokens") is not None:
                completion_tokens = int(usage["completion_tokens"])
        choices = event.get("choices") or []
        if not choices:
            continue
        choice = choices[0]
        if choice.get("finish_reason"):
            finish_reason = str(choice["finish_reason"])
        delta = choice.get("delta") or choice.get("message") or {}
        if isinstance(delta.get("reasoning_content"), str) and delta["reasoning_content"]:
            if ttft_ms is None:
                ttft_ms = (time.perf_counter() - start_time) * 1000.0
            reasoning_parts.append(delta["reasoning_content"])
        if isinstance(delta.get("content"), str) and delta["content"]:
            if ttft_ms is None:
                ttft_ms = (time.perf_counter() - start_time) * 1000.0
            content_parts.append(delta["content"])
        if isinstance(delta.get("tool_calls"), list):
            if ttft_ms is None:
                ttft_ms = (time.perf_counter() - start_time) * 1000.0
            for tc in delta["tool_calls"]:
                idx = int(tc.get("index", 0))
                slot = tool_call_accum.setdefault(
                    idx, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}}
                )
                if tc.get("id"):
                    slot["id"] = str(tc["id"])
                fn = tc.get("function") or {}
                if fn.get("name"):
                    slot["function"]["name"] += str(fn["name"])
                if fn.get("arguments"):
                    slot["function"]["arguments"] += str(fn["arguments"])
        lp = choice.get("logprobs")
        if isinstance(lp, dict) and lp.get("content"):
            logprobs.extend(lp["content"])

    elapsed_ms = (time.perf_counter() - start_time) * 1000.0
    final_ttft = elapsed_ms if ttft_ms is None else ttft_ms
    decode_s = max(1e-6, (elapsed_ms - final_ttft) / 1000.0)
    decode_tok_s: float | None = None
    if completion_tokens is not None and completion_tokens > 0:
        decode_tok_s = completion_tokens / decode_s
    elif chunk_count > 1:
        decode_tok_s = (chunk_count - 1) / decode_s

    return StreamResult(
        model=model,
        content="".join(content_parts),
        reasoning_content="".join(reasoning_parts),
        finish_reason=finish_reason,
        ttft_ms=round(final_ttft, 3),
        elapsed_ms=round(elapsed_ms, 3),
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        decode_tok_s=None if decode_tok_s is None else round(decode_tok_s, 3),
        logprobs=logprobs,
        tool_calls=[tool_call_accum[i] for i in sorted(tool_call_accum.keys())],
        chunk_count=chunk_count,
    )


class OpenAIStreamClient:
    """OpenAI-compatible streaming client with full-chain reasoning preservation."""

    def __init__(
        self,
        base_url: str,
        *,
        api_key: str | None = None,
        timeout_s: float | None = None,
        client: httpx.Client | None = None,
    ) -> None:
        normalized = base_url.rstrip("/")
        if not normalized.endswith("/v1"):
            normalized = f"{normalized}/v1"
        self.base_url = normalized
        self.api_key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY", "")
        self.timeout_s = timeout_s
        self._client = client

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def chat_stream(
        self,
        *,
        model: str,
        messages: Sequence[dict[str, Any]],
        **extra: Any,
    ) -> StreamResult:
        """Stream a chat completion over SSE and return full content, reasoning, and telemetry."""
        payload = build_chat_payload(model=model, messages=messages, stream=True, **extra)
        url = f"{self.base_url}/chat/completions"
        start_time = time.perf_counter()
        if self._client is not None:
            with self._client.stream("POST", url, headers=self._headers(), json=payload) as resp:
                resp.raise_for_status()
                return _parse_sse_lines(resp.iter_lines(), start_time, model)
        with httpx.Client(timeout=self.timeout_s) as client:
            with client.stream("POST", url, headers=self._headers(), json=payload) as resp:
                resp.raise_for_status()
                return _parse_sse_lines(resp.iter_lines(), start_time, model)

    async def achat_stream(
        self,
        *,
        model: str,
        messages: Sequence[dict[str, Any]],
        async_client: httpx.AsyncClient | None = None,
        **extra: Any,
    ) -> StreamResult:
        """Asynchronously stream a chat completion over SSE."""
        payload = build_chat_payload(model=model, messages=messages, stream=True, **extra)
        url = f"{self.base_url}/chat/completions"
        start_time = time.perf_counter()
        if async_client is not None:
            async with async_client.stream("POST", url, headers=self._headers(), json=payload) as resp:
                resp.raise_for_status()
                lines = [line async for line in resp.aiter_lines()]
                return _parse_sse_lines(lines, start_time, model)
        async with httpx.AsyncClient(timeout=self.timeout_s) as client:
            async with client.stream("POST", url, headers=self._headers(), json=payload) as resp:
                resp.raise_for_status()
                lines = [line async for line in resp.aiter_lines()]
                return _parse_sse_lines(lines, start_time, model)
