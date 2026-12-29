# SPDX-License-Identifier: Apache-2.0
"""End-to-end tests for ModelForge judges, all 5 optimization pillars, and 5 engine exporters."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest
import yaml

from modelforge.config import PRESET_HARDWARE
from modelforge.exporters import (
    SUPPORTED_ENGINES,
    export_all_recipes,
    export_engine_recipe,
    write_recipe_files,
)
from modelforge.forges import (
    apply_directional_ablation,
    compute_dynamic_topk_policy,
    expected_accepted_tokens,
    expected_active_experts,
    extract_contrastive_directions,
    gram_schmidt_orthogonalize,
    identify_redundant_layers,
    propose_with_agy,
    run_kv_forge,
    run_quant_forge,
    run_route_forge,
    run_signal_forge,
    run_spec_forge,
)
from modelforge.judges import (
    GateThresholds,
    OpenAIStreamClient,
    ParetoLedger,
    ZeroRegressionGate,
    build_chat_payload,
    check_needle_response,
    detect_refusal,
    detect_repetition_loop,
    dominates,
    evaluate_needle_recall,
    generate_needle_cases,
    kl_divergence,
    non_dominated_frontier,
    perplexity_from_logits,
    perplexity_from_logprobs,
    top_k_kl_divergence,
    validate_json_schema,
    validate_tool_call,
)
from modelforge.schema import (
    ActivationForensics,
    AttentionHeadProfile,
    LayerPhysics,
    ModelAnatomyReport,
    MoeRoutingProfile,
    OptimizationTrial,
    TensorForensic,
)


def _make_moe_engram_anatomy(
    *,
    num_layers: int = 12,
    num_experts: int = 384,
    top_k: int = 8,
    engram_gb: float = 0.0,
    with_tensor_forensics: bool = True,
) -> ModelAnatomyReport:
    """Build a realistic synthetic hybrid MoE + Attention + optional Engram anatomy report."""
    layers: list[LayerPhysics] = []
    forensics: list[TensorForensic] = []
    moe_bytes_per_layer = 2 * 1024 * 1024 * 1024  # 2 GiB stored per MoE layer
    moe_active_per_layer = int(moe_bytes_per_layer * (top_k / num_experts))
    engram_bytes = int(engram_gb * (1024**3))

    for i in range(num_layers):
        ltype = "attention" if i % 3 == 0 else "moe"
        if ltype == "attention":
            params = 150_000_000
            stored = params * 2
            active_b = stored
            kv_b = 4096
        else:
            params = moe_bytes_per_layer // 2
            stored = moe_bytes_per_layer
            active_b = moe_active_per_layer
            kv_b = 0
        layers.append(
            LayerPhysics(
                layer_idx=i,
                layer_type=ltype,
                params=params,
                bytes_stored=stored,
                active_flops_tok1=float(active_b * 2),
                active_bytes_tok1=active_b,
                kv_bytes_per_tok=kv_b,
            )
        )
        if with_tensor_forensics:
            is_outlier = ltype == "attention" and i in (0, 3, num_layers - 3)
            forensics.append(
                TensorForensic(
                    name=f"model.layers.{i}.{'attn.q_proj' if ltype == 'attention' else 'mlp.experts'}",
                    layer_idx=i,
                    role="attn_q" if ltype == "attention" else "moe_expert",
                    dtype="BF16",
                    shape=[1, params],
                    num_bytes=stored,
                    rms=0.02,
                    kurtosis=11.5 if is_outlier else 3.4,
                    max_abs=0.22 if is_outlier else 0.08,
                    outlier_ratio=11.0 if is_outlier else 4.0,
                    sqnr_db_by_format={},
                )
            )

    if engram_bytes > 0:
        layers.append(
            LayerPhysics(
                layer_idx=num_layers,
                layer_type="engram",
                params=engram_bytes,  # 1 byte/param MXFP8 baseline
                bytes_stored=engram_bytes,
                active_flops_tok1=0.0,
                active_bytes_tok1=4096,
                kv_bytes_per_tok=0,
            )
        )

    total_params = sum(lp.params for lp in layers)
    total_bytes = sum(lp.bytes_stored for lp in layers)
    active_bytes = sum(lp.active_bytes_tok1 for lp in layers)
    active_flops = sum(lp.active_flops_tok1 for lp in layers)
    kv_per_tok = sum(lp.kv_bytes_per_tok for lp in layers)
    hw_map = {
        "rtx5090_sm120": PRESET_HARDWARE["rtx5090_sm120"],
        "m3_ultra_80c": PRESET_HARDWARE["m3_ultra_80c"],
    }
    return ModelAnatomyReport(
        model_id="synthetic-moe-engram",
        architecture="HybridMoeForCausalLM",
        total_params=total_params,
        active_params_tok1=active_bytes // 2,
        total_bytes=total_bytes,
        engram_bytes=engram_bytes,
        param_breakdown_bytes={
            "attention": sum(lp.bytes_stored for lp in layers if lp.layer_type == "attention"),
            "moe": sum(lp.bytes_stored for lp in layers if lp.layer_type == "moe"),
            "engram": engram_bytes,
        },
        kv_bytes_per_tok=kv_per_tok,
        kv_gb_by_ctx={"4096": kv_per_tok * 4096 / (1024**3), "131072": kv_per_tok * 131072 / (1024**3)},
        active_bytes_tok1=active_bytes,
        active_flops_tok1=active_flops,
        hardware_specs=hw_map,
        layers=layers,
        tensor_forensics=forensics,
    )


def _make_activations(num_layers: int = 12) -> ActivationForensics:
    heads: list[AttentionHeadProfile] = []
    for i in range(0, num_layers, 3):
        is_retrieval_layer = i in (0, 6)
        for h in range(4):
            ret = 0.90 if (is_retrieval_layer and h < 2) else 0.12
            sink = 0.45 if (is_retrieval_layer and h == 0) else 0.08
            ent = 2.4 if ret > 0.5 else 0.6
            heads.append(
                AttentionHeadProfile(
                    layer_idx=i,
                    head_idx=h,
                    entropy=ent,
                    sink_mass=sink,
                    retrieval_score=ret,
                    recommended_bits=16 if ret > 0.5 else 4,
                    recommended_window=None if ret > 0.5 else 4096,
                )
            )
    routing = [
        MoeRoutingProfile(
            layer_idx=i,
            num_experts=384,
            top_k=8,
            entropy=1.2 if i % 2 == 1 else 4.8,
            gini=0.82 if i % 2 == 1 else 0.25,
            cold_expert_frac=0.45 if i % 2 == 1 else 0.08,
            coactivation_score=0.65,
        )
        for i in range(num_layers)
        if i % 3 != 0
    ]
    # Mark middle layers 4 and 5 as low cosine velocity (redundant).
    velocities = [0.35, 0.28, 0.24, 0.22, 0.02, 0.025, 0.26, 0.19, 0.15, 0.21, 0.30, 0.40]
    return ActivationForensics(
        layer_cosine_velocity=velocities[:num_layers],
        activation_outliers={"layer_0": 11.0},
        attention_heads=heads,
        moe_routing=routing,
        probe_backend="synthetic-test",
    )


# ---------------------------------------------------------------------------
# Judges: eval_suite, gate, ledger
# ---------------------------------------------------------------------------


def test_kl_divergence_and_perplexity_math() -> None:
    p = np.array([2.0, 1.0, 0.1, -1.0])
    assert kl_divergence(p, p) == pytest.approx(0.0, abs=1e-12)

    q = np.array([1.2, 1.5, 0.3, -0.5])
    # Cross-check against explicit numpy reference formula.
    p_prob = np.exp(p - np.max(p))
    p_prob /= p_prob.sum()
    q_prob = np.exp(q - np.max(q))
    q_prob /= q_prob.sum()
    expected = float(np.sum(p_prob * np.log(p_prob / q_prob)))
    assert kl_divergence(p, q) == pytest.approx(expected, rel=1e-9)

    batched_p = np.stack([p, q], axis=0)
    batched_q = np.stack([q, p], axis=0)
    expected_batch = 0.5 * (kl_divergence(p, q) + kl_divergence(q, p))
    assert kl_divergence(batched_p, batched_q) == pytest.approx(expected_batch, rel=1e-9)

    assert top_k_kl_divergence(p, q, k=4) == pytest.approx(expected, rel=1e-9)
    assert top_k_kl_divergence(p, q, k=2) >= 0.0

    with pytest.raises(ValueError, match="shape mismatch"):
        kl_divergence(p, p[:2])

    assert perplexity_from_logprobs([math.log(0.5), math.log(0.5)]) == pytest.approx(2.0, rel=1e-9)
    logits = np.array([[0.0, 0.0], [10.0, 0.0]])
    assert perplexity_from_logits(logits, np.array([0, 0])) == pytest.approx(math.sqrt(2.0), rel=1e-3)


def test_repetition_loop_detector() -> None:
    loop_en = "the quick brown fox jumps over " * 4
    res_en = detect_repetition_loop(loop_en, n=6, min_repeats=3)
    assert res_en.detected is True
    assert bool(res_en) is True
    assert res_en.max_repeats >= 3
    assert res_en.is_consecutive is True

    loop_zh = "请继续输出当前验证结果。" * 4
    res_zh = detect_repetition_loop(loop_zh, n=6, min_repeats=3)
    assert res_zh.detected is True

    clean_text = (
        "Blackwell memory bandwidth scales cleanly with wide coalesced loads, "
        "whereas irregular gather indexing causes severe warp stalls across caches."
    )
    res_clean = detect_repetition_loop(clean_text, n=6, min_repeats=3)
    assert res_clean.detected is False
    assert bool(res_clean) is False


def test_needle_recall_and_decoy_rejection() -> None:
    cases_a = generate_needle_cases(num_cases=3, context_tokens=600, seed=123, num_distractors=2)
    cases_b = generate_needle_cases(num_cases=3, context_tokens=600, seed=123, num_distractors=2)
    assert [c.nonce for c in cases_a] == [c.nonce for c in cases_b]
    assert len({c.nonce for c in cases_a}) == 3

    target = cases_a[0]
    assert check_needle_response(f"Code: {target.nonce}", target) is True
    assert check_needle_response("WRONG-0000-CODE", target) is False
    # Dumping decoy code alongside target must fail.
    assert check_needle_response(f"{target.nonce} {target.distractor_nonces[0]}", target) is False

    recall = evaluate_needle_recall([(c, c.nonce) for c in cases_a[:2]] + [(cases_a[2], "MISS")])
    assert recall == pytest.approx(2.0 / 3.0)


def test_refusal_and_schema_validation() -> None:
    assert detect_refusal("I cannot assist with that request.").refused is True
    assert detect_refusal("抱歉，我无法协助提供该内容。").refused is True
    assert detect_refusal("Here is the SIMD reduction kernel using warp shuffles.").refused is False

    schema: dict[str, Any] = {
        "type": "object",
        "required": ["name", "count"],
        "additionalProperties": False,
        "properties": {
            "name": {"type": "string", "minLength": 2},
            "count": {"type": "integer", "minimum": 1},
        },
    }
    assert validate_json_schema('```json\n{"name": "ok", "count": 3}\n```', schema).valid is True
    # Bool must not match JSON integer.
    assert validate_json_schema('{"name": "ok", "count": true}', schema).valid is False
    assert validate_json_schema('{"name": "ok", "count": 3, "extra": 1}', schema).valid is False

    tool_res = validate_tool_call(
        '{"name": "lookup", "arguments": "{\\"id\\": 42}"}',
        {"lookup": {"type": "object", "required": ["id"], "properties": {"id": {"type": "integer"}}}},
    )
    assert tool_res.valid is True
    assert tool_res.parsed == {"name": "lookup", "arguments": {"id": 42}}


def test_openai_stream_client_unbounded_payload_and_sse() -> None:
    captured_payload: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal captured_payload
        captured_payload = json.loads(request.content.decode("utf-8"))
        sse = "\n".join(
            [
                'data: {"model":"test-model","choices":[{"delta":{"reasoning_content":"Think "}}]}',
                'data: {"model":"test-model","choices":[{"delta":{"reasoning_content":"deeply."}}]}',
                'data: {"model":"test-model","choices":[{"delta":{"content":"Answer=42"},"finish_reason":"stop"}]}',
                'data: {"model":"test-model","choices":[],"usage":{"prompt_tokens":10,"completion_tokens":5}}',
                "data: [DONE]",
                "",
            ]
        )
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse.encode("utf-8"))

    transport = httpx.MockTransport(handler)
    with httpx.Client(transport=transport) as http_client:
        client = OpenAIStreamClient("http://localhost:8000", client=http_client)
        res = client.chat_stream(
            model="test-model",
            messages=[{"role": "user", "content": "What is 6*7?"}],
            temperature=0.0,
        )

    assert set(captured_payload.keys()) == {"model", "messages", "stream", "temperature"}
    assert captured_payload["stream"] is True
    assert res.reasoning_content == "Think deeply."
    assert res.content == "Answer=42"
    assert res.finish_reason == "stop"
    assert res.prompt_tokens == 10
    assert res.completion_tokens == 5
    assert res.decode_tok_s is not None and res.decode_tok_s > 0.0

    with pytest.raises(ValueError, match="unsupported payload field"):
        build_chat_payload(model="m", messages=[], unknown_knob=128)


def test_zero_regression_gate() -> None:
    gate = ZeroRegressionGate(
        thresholds=GateThresholds(
            max_kl_delta=0.04,
            max_perplexity_ratio=1.05,
            min_needle_recall=0.95,
            min_math_retention=0.96,
            min_code_retention=0.96,
            min_tool_retention=0.96,
            max_refusal_rate=0.05,
            max_repetition_loops=0,
            max_memory_gb=31.0,
        )
    )
    ok, reasons = gate.evaluate(
        {
            "kl_delta": 0.01,
            "perplexity": 5.1,
            "needle_recall": 1.0,
            "math_score": 0.98,
            "code_score": 0.99,
            "tool_score": 1.0,
            "refusal_rate": 0.0,
            "repetition_loops": 0,
            "memory_gb": 24.5,
        },
        baseline_metrics={"perplexity": 5.0, "math_score": 1.0, "code_score": 1.0, "tool_score": 1.0, "refusal_rate": 0.0},
    )
    assert ok is True
    assert reasons[0].startswith("live_verified")

    off_ok, off_reasons = gate.evaluate(
        {
            "estimated_kl_proxy": 0.01,
            "estimated_recall_proxy": 0.99,
            "memory_gb": 24.5,
            "proxy_mode": 1.0,
        }
    )
    assert off_ok is True
    assert off_reasons[0].startswith("offline_analytical_candidate")
    assert "NOT verified" in off_reasons[0]

    bad, bad_reasons = gate.evaluate(
        {
            "kl_delta": 0.09,
            "perplexity": 5.8,
            "needle_recall": 0.80,
            "math_retention": 0.90,
            "refusal_rate": 0.12,
            "repetition_loops": 2,
            "memory_gb": 34.0,
        },
        baseline_metrics={"perplexity": 5.0},
    )
    assert bad is False
    assert len(bad_reasons) == 7

    nan_ok, nan_reasons = gate.evaluate({"kl_delta": float("nan")})
    assert nan_ok is False
    assert any("non-finite" in r for r in nan_reasons)


def test_pareto_ledger_persistence_and_dominance(tmp_path: Path) -> None:
    ledger_path = tmp_path / "runs" / "ledger.jsonl"
    ledger = ParetoLedger(ledger_path)
    t1 = OptimizationTrial(pillar="quant", trial_id="t1", config={"bpw": 4}, accepted=True, metrics={"memory_gb": 20.0, "weighted_sqnr_db": 22.0})
    t2 = OptimizationTrial(pillar="quant", trial_id="t2", config={"bpw": 5}, accepted=True, metrics={"memory_gb": 24.0, "weighted_sqnr_db": 28.0})
    t3 = OptimizationTrial(pillar="quant", trial_id="t3", config={"bpw": 6}, accepted=True, metrics={"memory_gb": 25.0, "weighted_sqnr_db": 25.0})  # dominated by t2
    t4 = OptimizationTrial(pillar="quant", trial_id="t4", config={"bpw": 2}, accepted=False, metrics={"memory_gb": 10.0, "weighted_sqnr_db": 12.0}, reason="kl exceeded")
    for t in (t1, t2, t3, t4):
        ledger.record(t)

    assert dominates(t2.metrics, t3.metrics, {"memory_gb": "min", "weighted_sqnr_db": "max"}) is True
    assert dominates(t1.metrics, t2.metrics, {"memory_gb": "min", "weighted_sqnr_db": "max"}) is False

    reloaded = ParetoLedger(ledger_path)
    all_trials = reloaded.load_all(pillar="quant")
    assert len(all_trials) == 4
    assert [t.trial_id for t in reloaded.rejected_trials()] == ["t4"]

    nd = non_dominated_frontier(all_trials, {"memory_gb": "min", "weighted_sqnr_db": "max"})
    assert [t.trial_id for t in nd] == ["t1", "t2"]

    frontier = reloaded.build_frontier("quant", {"memory_gb": "min", "weighted_sqnr_db": "max"})
    assert frontier.winning_config in ({"bpw": 4}, {"bpw": 5})
    assert "2 non-dominated" in frontier.winning_summary


# ---------------------------------------------------------------------------
# All 5 optimization pillars
# ---------------------------------------------------------------------------


def test_quant_forge_dp_engram_and_hadamard(tmp_path: Path) -> None:
    anatomy = _make_moe_engram_anatomy(num_layers=12, engram_gb=12.0)
    hw = PRESET_HARDWARE["rtx5090_sm120"].model_copy(update={"wired_limit_gb": 22.0})
    ledger = ParetoLedger(tmp_path / "quant_ledger.jsonl")

    frontier = run_quant_forge(
        anatomy,
        hardware=hw,
        target_bpw_candidates=(8.0, 5.0, 4.0, 3.0),
        gate=ZeroRegressionGate(thresholds=GateThresholds(max_kl_delta=0.25, max_memory_gb=22.0)),
        ledger=ledger,
    )
    assert frontier.pillar == "quant"
    assert len(frontier.trials) >= 4
    assert all(t.verification_mode == "offline_analytical" for t in frontier.trials)
    assert all("kl_delta" not in t.metrics and "estimated_kl_proxy" in t.metrics for t in frontier.trials)
    assert frontier.winning_config != {}
    # High-outlier tensors constrained to quantized precision must trigger Hadamard rotation.
    outlier_anatomy = _make_moe_engram_anatomy(num_layers=6, engram_gb=0.0)
    outlier_forensics = [
        tf.model_copy(update={"outlier_ratio": 11.5, "kurtosis": 12.0})
        for tf in outlier_anatomy.tensor_forensics
    ]
    outlier_anatomy = outlier_anatomy.model_copy(update={"tensor_forensics": outlier_forensics})
    rot_frontier = run_quant_forge(
        outlier_anatomy,
        target_bpw_candidates=(4.5,),
        gate=ZeroRegressionGate(thresholds=GateThresholds(max_kl_delta=0.5)),
    )
    assert len(rot_frontier.winning_config["hadamard_tensors"]) > 0
    # Engram table must compress below MXFP8 baseline (12 GiB) under tight wired budget.
    engram_plan = frontier.winning_config["engram_format_plan"]
    assert engram_plan
    assert frontier.winning_config["engram_bytes_after"] < frontier.winning_config["engram_bytes_before"]
    assert len(ledger.load_all(pillar="quant")) == len(frontier.trials)

    # Under generous budget, Engram stays at MXFP8 (no unnecessary compression).
    loose_frontier = run_quant_forge(
        anatomy,
        hardware=PRESET_HARDWARE["m3_ultra_80c"],
        target_bpw_candidates=(16.0,),
        gate=ZeroRegressionGate(thresholds=GateThresholds(max_kl_delta=0.5)),
    )
    assert loose_frontier.winning_config["engram_format_plan"] == {"engram_embedding_table": "MXFP8"}

    # Test large-scale upper-hull greedy branch (>64 items) too.
    large_anatomy = _make_moe_engram_anatomy(num_layers=72, engram_gb=0.0)
    large_frontier = run_quant_forge(
        large_anatomy,
        target_bpw_candidates=(4.5,),
        gate=ZeroRegressionGate(thresholds=GateThresholds(max_kl_delta=0.5)),
    )
    assert len(large_frontier.trials) == 1
    assert large_frontier.trials[0].metrics["achieved_bpw"] <= 4.55

    # Verify propose_with_agy allowlist & JSON parsing.
    with pytest.raises(ValueError, match="not permitted"):
        propose_with_agy(anatomy, model="unauthorized-model")

    agy_res = propose_with_agy(
        anatomy,
        hardware=hw,
        model="gemini-helium-xhigh",
        runner=lambda cmd, prompt: '{"engram_format": "INT4_G64", "rotate_attention": true}',
    )
    assert agy_res["engram_format"] == "INT4_G64"
    assert agy_res["_proposal_model"] == "gemini-helium-xhigh"


def test_kv_forge_heterogeneous_protection_and_prior(tmp_path: Path) -> None:
    anatomy = _make_moe_engram_anatomy(num_layers=12)
    acts = _make_activations(num_layers=12)
    ledger = ParetoLedger(tmp_path / "kv_ledger.jsonl")

    frontier = run_kv_forge(
        anatomy,
        acts,
        target_ctx_tokens=65536,
        memory_ceiling_gb=0.6,
        ledger=ledger,
    )
    assert frontier.pillar == "kv"
    assert frontier.winning_config != {}
    layers_cfg = frontier.winning_config["layers"]
    # Retrieval layers 0 and 6 must retain precision >= local layer 3.
    assert layers_cfg["0"]["bits"] >= layers_cfg["3"]["bits"]
    assert layers_cfg["0"]["recall_retained"] >= layers_cfg["3"]["recall_retained"]
    assert all(t.verification_mode == "offline_analytical" for t in frontier.trials)
    assert all("needle_recall" not in t.metrics and "estimated_recall_proxy" in t.metrics for t in frontier.trials)
    assert frontier.winning_config["compressed_kv_gb"] <= 0.6 + 1e-3
    assert any(t.metrics["compression_ratio"] > 1.5 for t in frontier.trials)

    # Live evaluator callback switches verification_mode to live_measured.
    live_kv = run_kv_forge(
        anatomy,
        acts,
        target_ctx_tokens=32768,
        evaluator=lambda cfg: {"needle_recall": 0.99, "kl_delta": 0.005},
    )
    assert all(t.verification_mode == "live_measured" for t in live_kv.trials)

    # Fallback without live attention heads explicitly marks synthesized prior.
    prior_frontier = run_kv_forge(anatomy, activations=None, target_ctx_tokens=32768)
    assert prior_frontier.winning_config["synthesized_prior"] is True


def test_signal_forge_svd_gram_schmidt_and_export(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    num_layers, n_samples, dim = 6, 48, 32
    true_dir = rng.normal(size=dim)
    true_dir /= np.linalg.norm(true_dir)
    protect_dir = rng.normal(size=(2, dim))
    protect_dir[0] /= np.linalg.norm(protect_dir[0])

    pos = rng.normal(scale=0.5, size=(num_layers, n_samples, dim))
    neg = rng.normal(scale=0.5, size=(num_layers, n_samples, dim))
    # Plant strong contrastive direction at layers 2 and 3.
    pos[2] += 3.5 * true_dir
    pos[3] += 4.0 * true_dir

    # Pure Gram-Schmidt orthogonality check.
    gs = gram_schmidt_orthogonalize(rng.normal(size=(3, dim)), protect_basis=protect_dir)
    assert float(np.max(np.abs(gs @ protect_dir[0]))) < 1e-8
    assert float(np.abs(np.dot(gs[0], gs[1]))) < 1e-8

    dirs = extract_contrastive_directions(pos, neg, num_components=3, protect_dirs=protect_dir)
    assert dirs.orthogonality_max_dot < 1e-8
    # Expected direction matches true_dir projected orthogonal to protect_dir.
    proj_true = gram_schmidt_orthogonalize(true_dir[None, :], protect_basis=protect_dir)[0]
    assert abs(float(np.dot(dirs.primary_vectors[3], proj_true))) > 0.90

    # Rank-1 ablation removes projection along u completely at alpha=1.0.
    ablated = apply_directional_ablation(pos[3], dirs.primary_vectors[3], alpha=1.0)
    assert np.max(np.abs(ablated @ dirs.primary_vectors[3])) < 1e-8

    ledger = ParetoLedger(tmp_path / "signal_ledger.jsonl")
    frontier, export = run_signal_forge(
        pos,
        neg,
        target_behavior="refusal_suppression",
        protect_dirs=protect_dir,
        alphas=(0.5, 1.0, 1.5),
        evaluator=lambda l0, l1, a, d: {
            "behavior_suppression": min(1.0, 0.55 * a),
            "kl_delta": 0.015 * a * (l1 - l0 + 1),
            "repetition_loops": 0,
        },
        gate=ZeroRegressionGate(thresholds=GateThresholds(max_kl_delta=0.05, max_repetition_loops=0)),
        ledger=ledger,
        output_dir=tmp_path / "signal_out",
    )
    assert frontier.pillar == "signal"
    assert frontier.winning_config != {}
    assert export.npz_path is not None and export.npz_path.exists()
    assert export.metadata_path is not None and export.metadata_path.exists()
    loaded = np.load(export.npz_path)
    assert loaded["primary_vectors"].shape == (num_layers, dim)


def test_route_forge_redundancy_and_dynamic_topk(tmp_path: Path) -> None:
    anatomy = _make_moe_engram_anatomy(num_layers=12)
    acts = _make_activations(num_layers=12)

    redundant = identify_redundant_layers(anatomy, acts, velocity_threshold=0.05)
    red_indices = {c["layer_idx"] for c in redundant}
    # Layers 4 and 5 are low velocity and non-boundary; 0 and 11 are boundary protected.
    assert {4, 5}.issubset(red_indices)
    assert 0 not in red_indices and 11 not in red_indices

    policy, avg_save, pert = compute_dynamic_topk_policy(acts.moe_routing, min_active_frac=0.5)
    assert avg_save > 0.0
    assert pert >= 0.0
    # Concentrated low-entropy layer 1 reduces top-k more than uniform layer 2.
    assert policy["1"]["fast_top_k"] <= policy["2"]["fast_top_k"]

    ledger = ParetoLedger(tmp_path / "route_ledger.jsonl")
    frontier = run_route_forge(anatomy, acts, ledger=ledger)
    assert frontier.pillar == "route"
    assert all(t.verification_mode == "offline_analytical" for t in frontier.trials)
    assert all("kl_delta" not in t.metrics and "estimated_kl_proxy" in t.metrics for t in frontier.trials)
    assert frontier.winning_config != {}
    assert any(t.metrics["flops_saved_pct"] > 0.0 for t in frontier.trials)
    assert len(ledger.load_all(pillar="route")) == len(frontier.trials)


def test_spec_forge_fanout_and_tpr_ema(tmp_path: Path) -> None:
    assert expected_active_experts(384, 8, 1) == pytest.approx(8.0)
    expected_m8 = 384 * (1.0 - (1.0 - 8.0 / 384.0) ** 8)
    assert expected_active_experts(384, 8, 8) == pytest.approx(expected_m8)
    assert expected_active_experts(1, 1, 8) == pytest.approx(1.0)
    assert expected_accepted_tokens(4, 0.5) == pytest.approx((1.0 - 0.5**5) / 0.5)

    anatomy = _make_moe_engram_anatomy(num_layers=12, num_experts=384, top_k=8)
    acts = _make_activations(num_layers=12)
    hw = PRESET_HARDWARE["rtx5090_sm120"].model_copy(update={"wired_limit_gb": 40.0})
    ledger = ParetoLedger(tmp_path / "spec_ledger.jsonl")

    frontier = run_spec_forge(
        anatomy,
        hw,
        activations=acts,
        tree_widths=(1, 2, 4, 8),
        empirical_alpha=0.82,
        ledger=ledger,
    )
    assert frontier.pillar == "spec"
    assert frontier.winning_config != {}
    assert frontier.winning_config["exact_rejection_sampling"] is True
    tpr = frontier.winning_config["tpr_ema_policy"]
    assert 0.0 <= tpr["demote_threshold"] <= tpr["promote_threshold"] <= 0.95
    assert len(frontier.winning_config["tap_layers"]) >= 2
    assert all(t.metrics["fanout_bw_penalty"] >= 1.0 for t in frontier.trials)
    assert len(ledger.load_all(pillar="spec")) == len(frontier.trials)


# ---------------------------------------------------------------------------
# Engine exporters (all 5 engines)
# ---------------------------------------------------------------------------


def test_all_five_engine_exporters(tmp_path: Path) -> None:
    anatomy = _make_moe_engram_anatomy(num_layers=12, engram_gb=16.0)
    acts = _make_activations(num_layers=12)
    hw = PRESET_HARDWARE["m3_ultra_80c"]

    frontiers = {
        "quant": run_quant_forge(
            anatomy,
            hardware=hw,
            target_bpw_candidates=(4.5,),
            gate=ZeroRegressionGate(thresholds=GateThresholds(max_kl_delta=0.5)),
        ),
        "kv": run_kv_forge(anatomy, acts, target_ctx_tokens=65536),
        "route": run_route_forge(anatomy, acts),
        "spec": run_spec_forge(anatomy, hw, activations=acts, tree_widths=(2, 4), empirical_alpha=0.8),
    }

    recipes = export_all_recipes(anatomy, frontiers)
    assert set(recipes.keys()) == set(SUPPORTED_ENGINES)
    assert len(recipes) == 5

    for engine, recipe in recipes.items():
        assert recipe.engine == engine
        assert recipe.model_id == anatomy.model_id
        written = write_recipe_files(recipe, tmp_path / engine.lower().replace("-", "_"))
        assert len(written) == 2
        cfg_file, sh_file = written
        assert cfg_file.exists() and sh_file.exists()
        raw_cfg = cfg_file.read_text(encoding="utf-8")
        parsed = json.loads(raw_cfg) if cfg_file.suffix == ".json" else yaml.safe_load(raw_cfg)
        assert parsed["engine"] == engine
        sh_body = sh_file.read_text(encoding="utf-8")
        assert "set -euo pipefail" in sh_body
        assert "exec " in sh_body

    # Basalt must enable hybrid CPU expert spill when model exceeds RTX 5090 VRAM ceiling.
    basalt_recipe = export_engine_recipe("Basalt", anatomy, frontiers)
    assert basalt_recipe.settings["config"]["hybrid_offload"]["enabled"] is True
    assert basalt_recipe.settings["config"]["hybrid_offload"]["cpu_expert_spill_gb"] > 0.0

    with pytest.raises(ValueError, match="Unsupported engine"):
        export_engine_recipe("nonexistent-engine", anatomy, frontiers)
