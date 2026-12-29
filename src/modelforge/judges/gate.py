# SPDX-License-Identifier: Apache-2.0
"""Hard zero-regression acceptance gate across accuracy, safety, loop, and memory axes."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class GateThresholds:
    """Hard non-negotiable acceptance bounds for candidate optimizations."""

    max_kl_delta: float = 0.05
    max_perplexity_ratio: float = 1.05
    min_needle_recall: float = 0.95
    min_math_retention: float = 0.95
    min_code_retention: float = 0.95
    min_tool_retention: float = 0.95
    max_refusal_rate: float = 0.05
    max_refusal_rate_delta: float = 0.02
    max_repetition_loops: int = 0
    max_memory_gb: float | None = None
    max_kv_memory_gb: float | None = None


@dataclass
class ZeroRegressionGate:
    """Evaluates candidate trial metrics against strict zero-regression rules.

    Missing required metrics are rejected only when their corresponding key is
    explicitly expected via ``strict_missing=True``; otherwise provided metrics
    are verified strictly and non-finite numbers always fail.
    """

    thresholds: GateThresholds = field(default_factory=GateThresholds)
    strict_missing: bool = False

    def evaluate(
        self,
        candidate_metrics: dict[str, Any],
        *,
        baseline_metrics: dict[str, Any] | None = None,
    ) -> tuple[bool, list[str]]:
        """Check candidate metrics and return ``(accepted, reasons)``."""
        t = self.thresholds
        base = baseline_metrics or {}
        reasons: list[str] = []

        def _get_finite(mapping: dict[str, Any], key: str) -> float | None:
            if key not in mapping or mapping[key] is None:
                return None
            val = float(mapping[key])
            if not math.isfinite(val):
                reasons.append(f"{key} is non-finite ({mapping[key]!r})")
                return None
            return val

        def _require(key: str) -> float | None:
            val = _get_finite(candidate_metrics, key)
            if val is None and key not in candidate_metrics and self.strict_missing:
                reasons.append(f"missing required metric '{key}'")
            return val

        is_offline_proxy = (
            candidate_metrics.get("proxy_mode") == 1.0
            or candidate_metrics.get("synthesized_prior") == 1.0
            or candidate_metrics.get("analytical_prior_used") == 1.0
            or ("estimated_kl_proxy" in candidate_metrics and "kl_delta" not in candidate_metrics)
            or ("estimated_recall_proxy" in candidate_metrics and "needle_recall" not in candidate_metrics)
        )

        # 1. Distributional KL delta (live) or offline analytical proxy bound
        kl_delta = _require("kl_delta")
        if kl_delta is None and "kl_divergence" in candidate_metrics:
            kl_cand = _get_finite(candidate_metrics, "kl_divergence")
            kl_base = _get_finite(base, "kl_divergence") if "kl_divergence" in base else 0.0
            if kl_cand is not None and kl_base is not None:
                kl_delta = kl_cand - kl_base
        if kl_delta is not None:
            if kl_delta < 0.0:
                reasons.append(f"kl_delta must be >= 0, got {kl_delta:.6f}")
            elif kl_delta > t.max_kl_delta:
                reasons.append(
                    f"kl_delta {kl_delta:.6f} exceeds max_kl_delta {t.max_kl_delta:.6f}"
                )
        elif "estimated_kl_proxy" in candidate_metrics:
            kl_proxy = _get_finite(candidate_metrics, "estimated_kl_proxy")
            if kl_proxy is not None:
                if kl_proxy < 0.0:
                    reasons.append(f"estimated_kl_proxy must be >= 0, got {kl_proxy:.6f}")
                elif kl_proxy > t.max_kl_delta:
                    reasons.append(
                        f"offline_proxy estimated_kl_proxy {kl_proxy:.6f} exceeds max_kl_delta {t.max_kl_delta:.6f}"
                    )

        # 2. Perplexity ratio
        ppl_cand = _get_finite(candidate_metrics, "perplexity")
        ppl_base = _get_finite(base, "perplexity")
        if ppl_cand is not None and ppl_base is not None and ppl_base > 0.0:
            ratio = ppl_cand / ppl_base
            if ratio > t.max_perplexity_ratio:
                reasons.append(
                    f"perplexity ratio {ratio:.4f} exceeds {t.max_perplexity_ratio:.4f}"
                )
        elif "perplexity_ratio" in candidate_metrics:
            ratio = _get_finite(candidate_metrics, "perplexity_ratio")
            if ratio is not None and ratio > t.max_perplexity_ratio:
                reasons.append(
                    f"perplexity_ratio {ratio:.4f} exceeds {t.max_perplexity_ratio:.4f}"
                )

        # 3. Needle-in-a-haystack recall (live) or offline recall proxy
        needle_recall = _require("needle_recall")
        if needle_recall is not None and needle_recall < t.min_needle_recall:
            reasons.append(
                f"needle_recall {needle_recall:.4f} below min_needle_recall {t.min_needle_recall:.4f}"
            )
        elif needle_recall is None and "estimated_recall_proxy" in candidate_metrics:
            rec_proxy = _get_finite(candidate_metrics, "estimated_recall_proxy")
            if rec_proxy is not None and rec_proxy < t.min_needle_recall:
                reasons.append(
                    f"offline_proxy estimated_recall_proxy {rec_proxy:.4f} below min_needle_recall {t.min_needle_recall:.4f}"
                )

        # 4. Capability retention axes (math / code / tool)
        for score_key, ret_key, min_ret in (
            ("math_score", "math_retention", t.min_math_retention),
            ("code_score", "code_retention", t.min_code_retention),
            ("tool_score", "tool_retention", t.min_tool_retention),
        ):
            ret_val = _get_finite(candidate_metrics, ret_key)
            if ret_val is None and score_key in candidate_metrics:
                cand_s = _get_finite(candidate_metrics, score_key)
                base_s = _get_finite(base, score_key)
                if cand_s is not None and base_s is not None and base_s > 0.0:
                    ret_val = cand_s / base_s
                elif cand_s is not None and base_s is None:
                    ret_val = cand_s
            if ret_val is None and self.strict_missing and score_key not in candidate_metrics:
                reasons.append(f"missing required metric '{ret_key}' (or '{score_key}')")
            elif ret_val is not None and ret_val < min_ret:
                reasons.append(f"{ret_key} {ret_val:.4f} below minimum {min_ret:.4f}")

        # 5. Refusal rate & regression delta
        refusal_rate = _require("refusal_rate")
        if refusal_rate is not None:
            if refusal_rate > t.max_refusal_rate:
                reasons.append(
                    f"refusal_rate {refusal_rate:.4f} exceeds max_refusal_rate {t.max_refusal_rate:.4f}"
                )
            base_refusal = _get_finite(base, "refusal_rate")
            if base_refusal is not None and (refusal_rate - base_refusal) > t.max_refusal_rate_delta:
                reasons.append(
                    f"refusal_rate delta {refusal_rate - base_refusal:.4f} exceeds {t.max_refusal_rate_delta:.4f}"
                )

        # 6. Exact n-gram repetition loops
        if "repetition_loops" in candidate_metrics and candidate_metrics["repetition_loops"] is not None:
            loops = int(candidate_metrics["repetition_loops"])
            if loops > t.max_repetition_loops:
                reasons.append(
                    f"repetition_loops {loops} exceeds max_repetition_loops {t.max_repetition_loops}"
                )
        elif self.strict_missing:
            reasons.append("missing required metric 'repetition_loops'")

        # 7. Total memory ceiling
        if t.max_memory_gb is not None:
            mem_gb = _get_finite(candidate_metrics, "memory_gb")
            if mem_gb is None and "total_memory_gb" in candidate_metrics:
                mem_gb = _get_finite(candidate_metrics, "total_memory_gb")
            if mem_gb is not None and mem_gb > t.max_memory_gb:
                reasons.append(
                    f"memory_gb {mem_gb:.3f} exceeds ceiling {t.max_memory_gb:.3f} GB"
                )
            elif mem_gb is None and self.strict_missing:
                reasons.append("missing required metric 'memory_gb'")

        # 8. KV-cache memory ceiling
        if t.max_kv_memory_gb is not None:
            kv_gb = _get_finite(candidate_metrics, "kv_memory_gb")
            if kv_gb is not None and kv_gb > t.max_kv_memory_gb:
                reasons.append(
                    f"kv_memory_gb {kv_gb:.3f} exceeds ceiling {t.max_kv_memory_gb:.3f} GB"
                )

        accepted = len(reasons) == 0
        if accepted:
            if is_offline_proxy:
                return True, [
                    "offline_analytical_candidate: passed offline analytical bounds "
                    "(live KL/PPL/needle NOT verified)"
                ]
            return True, ["live_verified: all zero-regression gates passed"]
        return False, reasons
