# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for ModelForge real live evaluators (HTTP top-logprob KL & MLX logit KL/predicate)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from modelforge.evaluators.live_http import compute_top_logprob_kl
from modelforge.evaluators.live_mlx import (
    _bits_for_module_path,
    _quantize_global_kv_layers,
    compute_exact_logit_kl_and_ppl,
    live_mlx_results_to_trials,
    merge_live_mlx_into_dossier,
)
from modelforge.judges.gate import ZeroRegressionGate
from modelforge.judges.verify import verify_dossier
from modelforge.schema import FullDossier, ModelAnatomyReport


def test_exact_logit_kl_and_ppl_identity_and_divergence() -> None:
    rng = np.random.default_rng(7)
    base = rng.normal(0.0, 1.5, size=(12, 64)).astype(np.float32)
    targets = np.argmax(base, axis=-1)

    same = compute_exact_logit_kl_and_ppl(base, base, targets)
    assert same["kl_delta"] == 0.0
    assert same["max_token_kl"] == 0.0
    assert same["top1_agreement"] == 1.0
    assert math.isclose(same["perplexity_ratio"], 1.0, rel_tol=1e-6)

    perturbed = base + rng.normal(0.0, 0.8, size=base.shape).astype(np.float32)
    diff = compute_exact_logit_kl_and_ppl(base, perturbed, targets)
    assert diff["kl_delta"] > 0.01
    assert diff["max_token_kl"] >= diff["kl_delta"]
    assert diff["perplexity_ratio"] > 1.0
    assert 0.0 <= diff["top1_agreement"] <= 1.0

    # Gate rejects high live KL delta
    gate = ZeroRegressionGate()
    accepted, reasons = gate.evaluate(diff)
    assert not accepted
    assert any("kl_delta" in r or "perplexity_ratio" in r for r in reasons)


def test_compute_top_logprob_kl() -> None:
    base = [{"a": -0.1, "b": -2.5}, {"x": -0.2, "y": -1.8}]
    same = compute_top_logprob_kl(base, base)
    assert same["kl_delta"] == 0.0
    assert same["top1_agreement"] == 1.0
    assert math.isclose(same["perplexity_ratio"], 1.0, rel_tol=1e-6)

    shifted = [{"a": -1.5, "b": -0.3}, {"x": -0.2, "y": -1.8}]
    diff = compute_top_logprob_kl(base, shifted)
    assert diff["kl_delta"] > 0.1
    assert diff["top1_agreement"] == 0.5


def test_bits_for_module_path_mixed_precision() -> None:
    class _DummyWeight:
        shape = (512, 2048)

    class _DummyMod:
        weight = _DummyWeight()

    mod = _DummyMod()
    assert _bits_for_module_path("model.lm_head", mod, "mixed_4_6_8", 40) is None
    assert _bits_for_module_path("model.layers.0.mlp.down_proj", mod, "mixed_4_6_8", 40) == (8, 64)
    assert _bits_for_module_path("model.layers.20.self_attn.q_proj", mod, "mixed_4_6_8", 40) == (8, 64)
    assert _bits_for_module_path("model.layers.20.mlp.down_proj", mod, "mixed_4_6_8", 40) == (4, 64)
    assert _bits_for_module_path("model.layers.20.mlp.down_proj", mod, "uniform_4bit", 40) == (4, 64)


def test_exact_logit_kl_shape_mismatch_raises() -> None:
    with pytest.raises(ValueError):
        compute_exact_logit_kl_and_ppl(np.zeros((2, 4)), np.zeros((3, 4)))


def test_live_mlx_results_to_trials_and_verify_dossier(tmp_path: Path) -> None:
    anatomy = ModelAnatomyReport(
        model_id="dummy-test",
        model_path=str(tmp_path),
        architecture="qwen3",
        num_layers=2,
        hidden_size=64,
        vocab_size=128,
        total_params=1000,
        active_params_tok1=1000,
        total_bytes=2000,
        engram_bytes=0,
        kv_bytes_per_tok=128,
        active_bytes_tok1=2000,
        active_flops_tok1=2000,
    )
    dossier = FullDossier(anatomy=anatomy)
    dp = tmp_path / "dossier.json"
    dp.write_text(dossier.model_dump_json(indent=2), encoding="utf-8")

    quant_payload = {
        "model_path": str(tmp_path),
        "trials": [
            {
                "scheme": "mixed_4_6_8",
                "kl_delta": 0.012,
                "perplexity_ratio": 1.01,
                "memory_gb": 1.8,
                "decode_tok_s": 55.0,
            },
            {
                "scheme": "uniform_3bit",
                "kl_delta": 0.25,
                "perplexity_ratio": 1.35,
                "memory_gb": 0.9,
                "decode_tok_s": 70.0,
            },
        ],
    }
    kv_payload = {
        "model_path": str(tmp_path),
        "trials": [
            {
                "kv_bits": 8,
                "kv_group_size": 64,
                "kl_delta": 0.004,
                "perplexity_ratio": 1.003,
                "needle_recall": 1.0,
                "decode_tok_s": 42.0,
            }
        ],
    }
    sig_payload = {
        "model_path": str(tmp_path),
        "num_layers": 2,
        "hidden_dim": 64,
        "separation_scores": [0.4, 1.2],
        "orthogonality_max_dot": 1e-7,
    }

    q_trials = live_mlx_results_to_trials("quant", quant_payload)
    assert len(q_trials) == 2
    assert q_trials[0].accepted is True
    assert q_trials[1].accepted is False
    assert all(t.verification_mode == "live_measured" for t in q_trials)

    merge_live_mlx_into_dossier(dp, "quant", quant_payload)
    merge_live_mlx_into_dossier(dp, "kv", kv_payload)
    merge_live_mlx_into_dossier(dp, "signal", sig_payload)
    # Re-merging should be idempotent.
    merge_live_mlx_into_dossier(dp, "kv", kv_payload)

    cert = verify_dossier(dp)
    assert cert.passed is True
    proxy_check = next(c for c in cert.checks if c.name == "proxy_labeling_integrity")
    assert proxy_check.passed is True
    assert "4 live_measured" in proxy_check.detail
    assert "0 proxy masquerades" in proxy_check.detail


def test_quantize_global_kv_layers_keeps_rotating_bf16() -> None:
    class QuantizedKVCache:
        def __init__(self, bits: int, group_size: int) -> None:
            self.bits = bits
            self.group_size = group_size

    class KVCache:
        def to_quantized(self, group_size: int = 64, bits: int = 4) -> QuantizedKVCache:
            return QuantizedKVCache(bits=bits, group_size=group_size)

    class RotatingKVCache:
        def to_quantized(self, group_size: int = 64, bits: int = 4) -> None:
            raise AssertionError("RotatingKVCache must remain BF16 and not be quantized")

    cache = [RotatingKVCache(), KVCache(), RotatingKVCache(), KVCache()]
    q_cnt, r_cnt = _quantize_global_kv_layers(cache, 64, 8)
    assert (q_cnt, r_cnt) == (2, 2)
    assert type(cache[0]).__name__ == "RotatingKVCache"
    assert type(cache[1]).__name__ == "QuantizedKVCache"
    assert cache[1].bits == 8
    assert type(cache[2]).__name__ == "RotatingKVCache"
    assert type(cache[3]).__name__ == "QuantizedKVCache"
