# SPDX-License-Identifier: Apache-2.0
"""Real live-execution evaluators for ModelForge (OpenAI-compatible HTTP and Apple MLX)."""

from modelforge.evaluators.live_http import (
    build_http_evaluator,
    compute_top_logprob_kl,
    evaluate_http_ab,
)
from modelforge.evaluators.live_mlx import (
    compute_exact_logit_kl_and_ppl,
    evaluate_mlx_kv_plan,
    evaluate_mlx_quant_plan,
    extract_mlx_layer_metrics_and_steering,
)

__all__ = [
    "build_http_evaluator",
    "compute_exact_logit_kl_and_ppl",
    "compute_top_logprob_kl",
    "evaluate_http_ab",
    "evaluate_mlx_kv_plan",
    "evaluate_mlx_quant_plan",
    "extract_mlx_layer_metrics_and_steering",
]
