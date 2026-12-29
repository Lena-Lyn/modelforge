"""Convert ModelForge anatomy/forensic bottlenecks into KernelForge YAML campaigns."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml

from modelforge.schema import (
    ActivationForensics,
    KernelForgeHandoffSpec,
    ModelAnatomyReport,
)


def _slug(value: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", value.strip().lower()).strip("_")
    return cleaned[:48] or "model"


def _infer_dims_from_layers(report: ModelAnatomyReport) -> dict[str, int]:
    num_layers = sum(1 for layer in report.layers if layer.layer_type != "engram")
    moe_layers = [layer for layer in report.layers if layer.layer_type == "moe"]
    gdn_layers = [layer for layer in report.layers if layer.layer_type == "gdn"]
    mla_layers = [layer for layer in report.layers if layer.layer_type == "mla"]

    num_experts = 0
    top_k = 0
    mla_rank = 0
    for layer in moe_layers:
        for note in layer.notes:
            m_e = re.search(r"E=(\d+)", note)
            m_k = re.search(r"top_k=(\d+)", note)
            if m_e:
                num_experts = int(m_e.group(1))
            if m_k:
                top_k = int(m_k.group(1))
    for layer in mla_layers:
        for note in layer.notes:
            m_r = re.search(r"rank=(\d+)", note)
            if m_r:
                mla_rank = int(m_r.group(1))

    hidden = 4096
    inter = 11008
    for tf in report.tensor_forensics:
        if len(tf.shape) == 2 and tf.role in ("attention", "dense_mlp", "moe_routed"):
            if tf.role == "dense_mlp":
                inter, hidden = max(tf.shape), min(tf.shape)
                break
            hidden = min(tf.shape)
    return {
        "num_layers": num_layers,
        "moe_layers": len(moe_layers),
        "gdn_layers": len(gdn_layers),
        "mla_layers": len(mla_layers),
        "num_experts": num_experts,
        "top_k": top_k,
        "mla_rank": mla_rank,
        "hidden_size": hidden,
        "intermediate_size": inter,
    }


def _render_campaign_yaml(
    *,
    campaign_name: str,
    model_id: str,
    target_backend: str,
    bottleneck_kind: str,
    op_name: str,
    shapes: list[dict[str, int]],
    memory_layout: str,
    accuracy_contract: dict[str, Any],
    rationale: str,
) -> str:
    doc = {
        "schema_version": "kernelforge.campaign.v1",
        "campaign_name": campaign_name,
        "source_model": model_id,
        "target_backend": target_backend,
        "bottleneck_kind": bottleneck_kind,
        "kernel_contract": {
            "op_name": op_name,
            "memory_layout": memory_layout,
            "shapes": shapes,
            "accuracy": accuracy_contract,
        },
        "evaluation": {
            "verify_rebind": True,
            "cold_cache_flush": True,
            "metric": "dram_bw_utilization_and_us",
        },
        "rationale": rationale,
    }
    return yaml.safe_dump(doc, sort_keys=False, allow_unicode=True)


def build_kf_handoffs(
    report: ModelAnatomyReport,
    activations: ActivationForensics | None = None,
    target_backend: str | None = None,
) -> list[KernelForgeHandoffSpec]:
    """Generate actionable KernelForge YAML handoff specs from model bottlenecks."""
    if target_backend is None:
        if report.hardware_specs:
            target_backend = next(iter(report.hardware_specs.values())).backend
        else:
            target_backend = "cuda"

    slug = _slug(report.model_id)
    dims = _infer_dims_from_layers(report)
    handoffs: list[KernelForgeHandoffSpec] = []

    if dims["moe_layers"] > 0:
        w8 = next((p for p in report.fanout_curve if p.draft_width == 8), None)
        fanout_note = (
            f"M=8 activates {w8.expected_active_experts:.1f}/{dims['num_experts']} experts "
            f"({w8.bw_penalty_ratio:.2f}x DRAM read multiplier)."
            if w8
            else "Sparse MoE decode saturates DRAM bandwidth under speculative fanout."
        )
        layout = (
            "soa_mxfp4_block32_e8m0"
            if target_backend == "cuda"
            else "soa_q4_group32_simd"
            if target_backend == "metal"
            else "soa_fp4_or_int4_group32"
        )
        op_name = "moe_mxfp4_low_bw_decode" if target_backend == "cuda" else "moe_q4_low_bw_decode"
        shapes = [
            {
                "batch_tokens": m,
                "num_experts": dims["num_experts"] or 8,
                "top_k": dims["top_k"] or 2,
                "hidden_size": dims["hidden_size"],
                "intermediate_size": dims["intermediate_size"],
            }
            for m in (1, 4, 8, 256, 1024)
        ]
        accuracy = {
            "reference_dtype": "bf16",
            "max_kl_delta": 0.01,
            "rtol": 1e-2,
            "atol": 2e-2,
        }
        rationale = (
            f"{dims['moe_layers']} MoE layers detected. {fanout_note} "
            "Optimize fused router-dispatch + SoA quantized expert GEMV/grouped GEMM."
        )
        name = f"{slug}_{op_name}_{target_backend}"
        handoffs.append(
            KernelForgeHandoffSpec(
                campaign_name=name,
                target_backend=target_backend,
                bottleneck_kind="memory_bw_moe_decode",
                op_name=op_name,
                shapes=shapes,
                memory_layout=layout,
                accuracy_contract=accuracy,
                rationale=rationale,
                campaign_yaml=_render_campaign_yaml(
                    campaign_name=name,
                    model_id=report.model_id,
                    target_backend=target_backend,
                    bottleneck_kind="memory_bw_moe_decode",
                    op_name=op_name,
                    shapes=shapes,
                    memory_layout=layout,
                    accuracy_contract=accuracy,
                    rationale=rationale,
                ),
            )
        )

    if dims["mla_layers"] > 0:
        op_name = "mla_sparse_fused_unpack_attn"
        layout = "paged_latent_kv_fp8_rope_bf16"
        shapes = [
            {
                "ctx_tokens": ctx,
                "kv_lora_rank": dims["mla_rank"] or 512,
                "hidden_size": dims["hidden_size"],
            }
            for ctx in (4096, 32768, 131072)
        ]
        accuracy = {"reference_dtype": "bf16", "max_abs_err": 1.5e-2, "rtol": 1e-2}
        rationale = (
            f"{dims['mla_layers']} MLA layers detected ({report.kv_bytes_per_tok / 1024:.1f} KiB/tok). "
            "Fuse compressed latent KV dequantization directly inside Flash/Paged decode."
        )
        name = f"{slug}_{op_name}_{target_backend}"
        handoffs.append(
            KernelForgeHandoffSpec(
                campaign_name=name,
                target_backend=target_backend,
                bottleneck_kind="scalar_unpack_mla_kv",
                op_name=op_name,
                shapes=shapes,
                memory_layout=layout,
                accuracy_contract=accuracy,
                rationale=rationale,
                campaign_yaml=_render_campaign_yaml(
                    campaign_name=name,
                    model_id=report.model_id,
                    target_backend=target_backend,
                    bottleneck_kind="scalar_unpack_mla_kv",
                    op_name=op_name,
                    shapes=shapes,
                    memory_layout=layout,
                    accuracy_contract=accuracy,
                    rationale=rationale,
                ),
            )
        )

    if dims["gdn_layers"] > 0:
        op_name = "gdn_chunked_delta_recurrence"
        layout = "head_major_state_bf16_conv_ring"
        shapes = [
            {"chunk_tokens": c, "hidden_size": dims["hidden_size"]}
            for c in (1, 64, 256, 1024)
        ]
        accuracy = {"reference_dtype": "fp32_accum", "max_abs_err": 1e-2, "rtol": 1e-2}
        rationale = (
            f"{dims['gdn_layers']} hybrid GDN/linear-attention layers detected. "
            "Fuse causal depthwise conv1d, decay gating, and recurrent state update to eliminate launch gaps."
        )
        name = f"{slug}_{op_name}_{target_backend}"
        handoffs.append(
            KernelForgeHandoffSpec(
                campaign_name=name,
                target_backend=target_backend,
                bottleneck_kind="recurrent_state_fusion",
                op_name=op_name,
                shapes=shapes,
                memory_layout=layout,
                accuracy_contract=accuracy,
                rationale=rationale,
                campaign_yaml=_render_campaign_yaml(
                    campaign_name=name,
                    model_id=report.model_id,
                    target_backend=target_backend,
                    bottleneck_kind="recurrent_state_fusion",
                    op_name=op_name,
                    shapes=shapes,
                    memory_layout=layout,
                    accuracy_contract=accuracy,
                    rationale=rationale,
                ),
            )
        )

    kv_128k = report.kv_gb_by_ctx.get("131072", 0.0)
    if dims["mla_layers"] == 0 and (report.kv_bytes_per_tok >= 65536 or kv_128k >= 8.0):
        op_name = "gqa_splitkv_hetero_quant_decode"
        layout = "paged_kv_sink_bf16_local_int4_g32"
        shapes = [
            {"ctx_tokens": ctx, "kv_bytes_per_tok": report.kv_bytes_per_tok}
            for ctx in (4096, 32768, 131072, 262144)
        ]
        accuracy = {"reference_dtype": "bf16", "max_kl_delta": 0.01, "retrieval_recall_min": 0.99}
        rationale = (
            f"High GQA KV footprint ({report.kv_bytes_per_tok / 1024:.1f} KiB/tok, "
            f"{kv_128k:.2f} GiB @ 128K ctx). Optimize Split-KV decode supporting mixed-precision heads."
        )
        name = f"{slug}_{op_name}_{target_backend}"
        handoffs.append(
            KernelForgeHandoffSpec(
                campaign_name=name,
                target_backend=target_backend,
                bottleneck_kind="high_width_kv_bw",
                op_name=op_name,
                shapes=shapes,
                memory_layout=layout,
                accuracy_contract=accuracy,
                rationale=rationale,
                campaign_yaml=_render_campaign_yaml(
                    campaign_name=name,
                    model_id=report.model_id,
                    target_backend=target_backend,
                    bottleneck_kind="high_width_kv_bw",
                    op_name=op_name,
                    shapes=shapes,
                    memory_layout=layout,
                    accuracy_contract=accuracy,
                    rationale=rationale,
                ),
            )
        )

    if any(tf.outlier_ratio > 12.0 or tf.kurtosis > 30.0 for tf in report.tensor_forensics):
        worst = max(report.tensor_forensics, key=lambda t: t.outlier_ratio)
        op_name = "fused_fwht_hadamard_quant_gemv"
        layout = "rotated_weight_soa_group32"
        shapes = [
            {"m": 1, "k": worst.shape[-1] if worst.shape else dims["hidden_size"], "n": worst.shape[0] if worst.shape else dims["hidden_size"]},
        ]
        accuracy = {"reference_dtype": "bf16", "min_sqnr_db": 18.0, "rtol": 1e-2}
        rationale = (
            f"Heavy-tailed weight outlier detected in {worst.name} "
            f"(outlier_ratio={worst.outlier_ratio:.1f}x, kurtosis={worst.kurtosis:.1f}). "
            "Fuse fast Walsh-Hadamard rotation directly into quantized GEMV activation load."
        )
        name = f"{slug}_{op_name}_{target_backend}"
        handoffs.append(
            KernelForgeHandoffSpec(
                campaign_name=name,
                target_backend=target_backend,
                bottleneck_kind="quant_outlier_rotation",
                op_name=op_name,
                shapes=shapes,
                memory_layout=layout,
                accuracy_contract=accuracy,
                rationale=rationale,
                campaign_yaml=_render_campaign_yaml(
                    campaign_name=name,
                    model_id=report.model_id,
                    target_backend=target_backend,
                    bottleneck_kind="quant_outlier_rotation",
                    op_name=op_name,
                    shapes=shapes,
                    memory_layout=layout,
                    accuracy_contract=accuracy,
                    rationale=rationale,
                ),
            )
        )

    if activations and activations.moe_routing:
        worst_moe = max(activations.moe_routing, key=lambda r: r.gini)
        if worst_moe.gini >= 0.45:
            op_name = "moe_skewed_load_balanced_dispatch"
            layout = "hot_cold_expert_split_soa"
            shapes = [
                {
                    "num_experts": worst_moe.num_experts,
                    "top_k": worst_moe.top_k,
                    "hidden_size": dims["hidden_size"],
                }
            ]
            accuracy = {"reference_dtype": "bf16", "max_kl_delta": 0.005}
            rationale = (
                f"Layer {worst_moe.layer_idx} shows skewed routing (gini={worst_moe.gini:.3f}, "
                f"cold_frac={worst_moe.cold_expert_frac:.2f}). Co-locate hot experts in fast memory."
            )
            name = f"{slug}_{op_name}_{target_backend}"
            handoffs.append(
                KernelForgeHandoffSpec(
                    campaign_name=name,
                    target_backend=target_backend,
                    bottleneck_kind="moe_routing_imbalance",
                    op_name=op_name,
                    shapes=shapes,
                    memory_layout=layout,
                    accuracy_contract=accuracy,
                    rationale=rationale,
                    campaign_yaml=_render_campaign_yaml(
                        campaign_name=name,
                        model_id=report.model_id,
                        target_backend=target_backend,
                        bottleneck_kind="moe_routing_imbalance",
                        op_name=op_name,
                        shapes=shapes,
                        memory_layout=layout,
                        accuracy_contract=accuracy,
                        rationale=rationale,
                    ),
                )
            )

    if not handoffs:
        op_name = "dense_quant_matvec_decode"
        layout = "soa_group32_coalesced"
        shapes = [
            {"m": 1, "k": dims["hidden_size"], "n": dims["intermediate_size"]},
            {"m": 1, "k": dims["hidden_size"], "n": dims["hidden_size"]},
        ]
        accuracy = {"reference_dtype": "bf16", "max_abs_err": 1e-2, "rtol": 1e-2}
        rationale = (
            "Dense memory-bound tok=1 decode. Optimize coalesced quantized matvec kernel "
            "for sustained DRAM/SLC bandwidth utilization."
        )
        name = f"{slug}_{op_name}_{target_backend}"
        handoffs.append(
            KernelForgeHandoffSpec(
                campaign_name=name,
                target_backend=target_backend,
                bottleneck_kind="memory_bw_dense_decode",
                op_name=op_name,
                shapes=shapes,
                memory_layout=layout,
                accuracy_contract=accuracy,
                rationale=rationale,
                campaign_yaml=_render_campaign_yaml(
                    campaign_name=name,
                    model_id=report.model_id,
                    target_backend=target_backend,
                    bottleneck_kind="memory_bw_dense_decode",
                    op_name=op_name,
                    shapes=shapes,
                    memory_layout=layout,
                    accuracy_contract=accuracy,
                    rationale=rationale,
                ),
            )
        )

    return handoffs


def write_handoffs_yaml(handoffs: list[KernelForgeHandoffSpec], out_dir: str | Path) -> list[Path]:
    """Persist each handoff spec's campaign YAML to ``out_dir`` and return written paths."""
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for spec in handoffs:
        out_path = target / f"{spec.campaign_name}.yaml"
        out_path.write_text(spec.campaign_yaml, encoding="utf-8")
        written.append(out_path)
    return written


__all__ = ["build_kf_handoffs", "write_handoffs_yaml"]
