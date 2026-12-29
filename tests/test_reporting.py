# SPDX-FileCopyrightText: Copyright (c) 2026 ModelForge Contributors
# SPDX-License-Identifier: Apache-2.0

"""Tests for ModelForge vector SVG charts and 6-chapter HTML5/PDF manual generation."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from modelforge.reporting import (
    count_pdf_pages,
    find_chrome_binary,
    render_manual_html,
    render_manual_pdf,
    svg_bloat_and_kv_entropy,
    svg_expert_fanout,
    svg_param_breakdown,
    svg_pareto_frontiers,
    svg_quant_sqnr_heatmap,
    svg_roofline_and_chunks,
)
from modelforge.schema import (
    ActivationForensics,
    ArchitectureVerdict,
    AttentionHeadProfile,
    EngineRecipe,
    FullDossier,
    HardwareSpec,
    KernelForgeHandoffSpec,
    LayerPhysics,
    ModelAnatomyReport,
    MoeRoutingProfile,
    OptimizationTrial,
    ParetoFrontier,
    PrefillChunkPoint,
    RooflineMetrics,
    SpeculativeFanoutPoint,
    TensorForensic,
)


def _sample_dossier(*, include_activations: bool = True) -> FullDossier:
    hw_gpu = HardwareSpec(
        name="Reference GPU 32G",
        backend="cuda",
        compute_tflops_bf16=209.5,
        dram_bw_gb_s=1792.0,
        slc_or_l2_mb=96.0,
        memory_capacity_gb=32.0,
        wired_limit_gb=30.0,
        supports_fp4=True,
        supports_fp8=True,
    )
    hw_uma = HardwareSpec(
        name="Reference UMA 512G",
        backend="metal",
        compute_tflops_bf16=27.54,
        dram_bw_gb_s=686.1,
        slc_or_l2_mb=64.0,
        memory_capacity_gb=512.0,
        wired_limit_gb=464.0,
        supports_fp4=False,
        supports_fp8=True,
        supports_nax=True,
    )
    rooflines = {
        "ref_gpu": RooflineMetrics(
            hardware_name=hw_gpu.name,
            model_bytes_gb=64.0,
            active_bytes_gb=6.2,
            wired_headroom_gb=0.0,
            wired_overflow_gb=34.0,
            fits_wired=False,
            arithmetic_intensity=4.2,
            ridge_point=116.9,
            bw_tok_s_cap=289.0,
            compute_tok_s_cap=8050.0,
            effective_tok_s_cap=289.0,
            is_memory_bound=True,
            kv_fit_ctx_tokens=0,
            slc_pressure_ratio=66.1,
        ),
        "ref_uma": RooflineMetrics(
            hardware_name=hw_uma.name,
            model_bytes_gb=64.0,
            active_bytes_gb=6.2,
            wired_headroom_gb=400.0,
            wired_overflow_gb=0.0,
            fits_wired=True,
            arithmetic_intensity=4.2,
            ridge_point=40.1,
            bw_tok_s_cap=110.6,
            compute_tok_s_cap=1059.0,
            effective_tok_s_cap=110.6,
            is_memory_bound=True,
            kv_fit_ctx_tokens=1_048_576,
            slc_pressure_ratio=99.2,
        ),
    }
    prefill = [
        PrefillChunkPoint(
            chunk_tokens=256,
            tokens_per_expert=4.0,
            mma_tile_util_pct=25.0,
            dram_read_gb=64.0,
            compute_tok_s_cap=1200.0,
            bw_tok_s_cap=10700.0,
            effective_tok_s_cap=1200.0,
        ),
        PrefillChunkPoint(
            chunk_tokens=512,
            tokens_per_expert=8.0,
            mma_tile_util_pct=50.0,
            dram_read_gb=64.0,
            compute_tok_s_cap=2100.0,
            bw_tok_s_cap=10700.0,
            effective_tok_s_cap=2100.0,
        ),
        PrefillChunkPoint(
            chunk_tokens=1024,
            tokens_per_expert=16.0,
            mma_tile_util_pct=78.0,
            dram_read_gb=64.0,
            compute_tok_s_cap=3200.0,
            bw_tok_s_cap=5400.0,
            effective_tok_s_cap=3200.0,
        ),
        PrefillChunkPoint(
            chunk_tokens=2048,
            tokens_per_expert=32.0,
            mma_tile_util_pct=92.0,
            dram_read_gb=64.0,
            compute_tok_s_cap=3600.0,
            bw_tok_s_cap=3100.0,
            effective_tok_s_cap=3100.0,
        ),
        PrefillChunkPoint(
            chunk_tokens=4096,
            tokens_per_expert=64.0,
            mma_tile_util_pct=96.0,
            dram_read_gb=64.0,
            compute_tok_s_cap=3800.0,
            bw_tok_s_cap=2200.0,
            effective_tok_s_cap=2200.0,
        ),
    ]
    fanout = [
        SpeculativeFanoutPoint(
            draft_width=1,
            expected_active_experts=8.0,
            expert_weight_gb=4.0,
            bw_penalty_ratio=1.0,
        ),
        SpeculativeFanoutPoint(
            draft_width=2,
            expected_active_experts=15.5,
            expert_weight_gb=7.75,
            bw_penalty_ratio=1.94,
        ),
        SpeculativeFanoutPoint(
            draft_width=4,
            expected_active_experts=29.2,
            expert_weight_gb=14.6,
            bw_penalty_ratio=3.65,
        ),
        SpeculativeFanoutPoint(
            draft_width=8,
            expected_active_experts=51.9,
            expert_weight_gb=25.9,
            bw_penalty_ratio=6.49,
        ),
    ]
    forensics = [
        TensorForensic(
            name=f"model.layers.{i}.mlp.gate_proj.weight",
            layer_idx=i,
            role="moe_gate" if i % 2 == 0 else "attn_qkv",
            dtype="BF16",
            shape=[4096, 4096],
            num_bytes=33_554_432,
            rms=0.02 + 0.002 * i,
            kurtosis=3.2 + (24.0 if i == 5 else i * 1.4),
            max_abs=0.18 + (0.45 if i == 5 else 0.02 * i),
            outlier_ratio=5.2 + (9.4 if i == 5 else i * 0.5),
            sqnr_db_by_format={
                "FP8_E4M3": 39.2 - i * 0.3,
                "MXFP4": 25.0 - i * 0.5,
                "NVFP4": 27.6 - i * 0.4,
                "INT4_G64": 24.4 - i * 0.6,
                "INT4_G32": 26.8 - i * 0.4,
                "INT3_G32": 18.2 - i * 0.5,
                "INT2_G32": 10.4 - i * 0.4,
            },
        )
        for i in range(10)
    ]
    layers = [
        LayerPhysics(
            layer_idx=i,
            layer_type="moe" if i % 2 == 0 else "attention",
            params=1_000_000_000 if i % 2 == 0 else 250_000_000,
            bytes_stored=2_000_000_000 if i % 2 == 0 else 500_000_000,
            active_flops_tok1=4.2e8,
            active_bytes_tok1=220_000_000,
            kv_bytes_per_tok=0 if i % 2 == 0 else 32_768,
        )
        for i in range(6)
    ]
    anatomy = ModelAnatomyReport(
        model_id="org/synthetic-moe-64b",
        architecture="SyntheticMoeForCausalLM",
        total_params=32_000_000_000,
        active_params_tok1=3_100_000_000,
        total_bytes=64 * 1024**3,
        engram_bytes=8 * 1024**3,
        param_breakdown_bytes={
            "dense": 6 * 1024**3,
            "moe": 36 * 1024**3,
            "engram": 8 * 1024**3,
            "attention": 9 * 1024**3,
            "head": 4 * 1024**3,
            "draft": 1 * 1024**3,
        },
        kv_bytes_per_tok=98_304,
        kv_gb_by_ctx={
            "4096": 0.38,
            "32768": 3.0,
            "131072": 12.0,
            "262144": 24.0,
            "524288": 48.0,
            "1048576": 96.0,
        },
        active_bytes_tok1=6 * 1024**3,
        active_flops_tok1=2.6e10,
        hardware_specs={"ref_gpu": hw_gpu, "ref_uma": hw_uma},
        rooflines=rooflines,
        prefill_scaling=prefill,
        fanout_curve=fanout,
        layers=layers,
        tensor_forensics=forensics,
        verdicts=[
            ArchitectureVerdict(
                category="brilliance",
                title="High Active Sparsity Ratio",
                severity="info",
                evidence_metric="9.7% active / tok",
                explanation="Sparse expert routing keeps decode bandwidth well below dense equivalents.",
                recommendation="Preserve FP8/BF16 router gates to maintain routing fidelity.",
            ),
            ArchitectureVerdict(
                category="bloat",
                title="Oversized Engram Lookup Partition",
                severity="medium",
                evidence_metric="8.0 GiB (12.5%)",
                explanation="Cold lookup shards occupy scarce memory headroom during single-stream decode.",
                recommendation="Compress Engram tables to 4-bit grouped quantization under tight budgets.",
            ),
            ArchitectureVerdict(
                category="bottleneck",
                title="Speculative Fanout Bandwidth Cliff",
                severity="high",
                evidence_metric="6.49x BW at M=8",
                explanation="Wide verify trees activate >50% of distinct experts per step.",
                recommendation="Cap speculative verify width at M=2..3 with adaptive promotion gating.",
            ),
        ],
        warnings=["Model exceeds single 32 GiB GPU wired budget before quantization."],
    )
    activations = (
        ActivationForensics(
            layer_cosine_velocity=[0.28, 0.19, 0.04, 0.03, 0.21, 0.16, 0.07, 0.24],
            activation_outliers={"L05.mlp": 14.6, "L02.attn": 7.1},
            attention_heads=[
                AttentionHeadProfile(
                    layer_idx=li,
                    head_idx=hi,
                    entropy=0.4 + 0.35 * ((li + hi) % 6),
                    sink_mass=0.22 if hi == 0 else 0.05,
                    retrieval_score=0.92 if hi in (0, 3) else 0.25,
                    recommended_bits=16 if hi in (0, 3) else 4,
                )
                for li in range(6)
                for hi in range(8)
            ],
            moe_routing=[
                MoeRoutingProfile(
                    layer_idx=li * 2,
                    num_experts=128,
                    top_k=8,
                    entropy=4.1 - 0.1 * li,
                    gini=0.28 + 0.03 * li,
                    cold_expert_frac=0.14 + 0.02 * li,
                    coactivation_score=0.61,
                )
                for li in range(4)
            ],
            probe_backend="synthetic-test",
            notes=["Synthetic activation telemetry for layout verification."],
        )
        if include_activations
        else ActivationForensics(probe_backend="none", notes=["Static-only run."])
    )
    q_trials = [
        OptimizationTrial(
            pillar="QuantForge",
            trial_id="qf-001",
            config={"recipe": "MXFP4+FP8_outliers"},
            accepted=True,
            metrics={"bytes_saved_pct": 52.0, "weighted_sqnr_db": 26.8},
            reason="Passed SQNR floor & wired limit.",
        ),
        OptimizationTrial(
            pillar="QuantForge",
            trial_id="qf-002",
            config={"recipe": "INT2_uniform"},
            accepted=False,
            metrics={"bytes_saved_pct": 79.0, "weighted_sqnr_db": 10.2},
            reason="Rejected: KL divergence exceeded gate.",
        ),
    ]
    kv_trials = [
        OptimizationTrial(
            pillar="KVForge",
            trial_id="kv-001",
            config={"retrieval_bits": 16, "local_bits": 4},
            accepted=True,
            metrics={"compression_ratio": 3.1, "retrieval_recall": 0.992},
            reason="Needle recall preserved.",
        ),
    ]
    frontiers = {
        "QuantForge": ParetoFrontier(
            pillar="QuantForge",
            trials=q_trials,
            winning_config={"recipe": "MXFP4+FP8_outliers", "hadamard": True},
            winning_summary="52.0% footprint reduction @ 26.8 dB weighted SQNR",
        ),
        "KVForge": ParetoFrontier(
            pillar="KVForge",
            trials=kv_trials,
            winning_config={"retrieval_bits": 16, "local_bits": 4},
            winning_summary="3.1x KV compression @ 99.2% needle recall",
        ),
    }
    recipes = {
        "lumenfold": EngineRecipe(
            engine="lumenfold",
            model_id=anatomy.model_id,
            settings={"quant": "mxfp4_mixed", "spec_verify_width": 3, "kv_dtype": "fp8"},
            artifacts=["lumenfold_recipe.yaml"],
        ),
        "oMLX": EngineRecipe(
            engine="oMLX",
            model_id=anatomy.model_id,
            settings={"kv_bits": 4, "retrieval_head_guard": True},
            artifacts=["omlx_recipe.json"],
        ),
    }
    handoffs = [
        KernelForgeHandoffSpec(
            campaign_name="moe_mxfp4_decode_v1",
            target_backend="metal",
            bottleneck_kind="memory-bandwidth-bound",
            op_name="moe_group_matvec_mxfp4",
            shapes=[{"M": 1, "K": 4096, "N": 14336}],
            memory_layout="row_major_soa_scales",
            accuracy_contract={"rel_l2": 1e-2, "all_finite": True},
            rationale="MoE decode reaches only ~58% DRAM ceiling under scalar scale unpack.",
            campaign_yaml="campaign: moe_mxfp4_decode_v1\nbackend: metal\nop: moe_group_matvec_mxfp4\n",
        )
    ]
    return FullDossier(
        anatomy=anatomy,
        activations=activations,
        frontiers=frontiers,
        recipes=recipes,
        handoffs=handoffs,
        rejected_ledger=[q_trials[1]],
    )


def _assert_valid_svg(svg: str) -> ET.Element:
    assert svg.lstrip().startswith("<svg")
    assert svg.rstrip().endswith("</svg>")
    root = ET.fromstring(svg)
    assert root.tag.endswith("svg")
    return root


def test_all_six_svg_charts_are_well_formed_xml() -> None:
    dossier = _sample_dossier(include_activations=True)
    an = dossier.anatomy
    act = dossier.activations

    charts = [
        svg_param_breakdown(
            an.param_breakdown_bytes,
            total_params=an.total_params,
            active_params_tok1=an.active_params_tok1,
        ),
        svg_param_breakdown(an.param_breakdown_bytes, lang="zh", title='Test "A" & <B>'),
        svg_roofline_and_chunks(
            [{"label": "tok=1", "ai": 4.2, "tflops": 2.9}, {"label": "B=8", "ai": 33.6, "tflops": 23.0}],
            an.prefill_scaling,
            compute_tflops_bf16=27.54,
            dram_bw_gb_s=686.1,
            slc_or_l2_bw_gb_s=7651.0,
            hardware_name="Reference UMA",
        ),
        svg_expert_fanout(an.fanout_curve, num_experts=128, top_k=8),
        svg_quant_sqnr_heatmap(an.tensor_forensics),
        svg_bloat_and_kv_entropy(act.layer_cosine_velocity, act.attention_heads),
        svg_pareto_frontiers(list(dossier.frontiers.values())),
    ]
    for svg in charts:
        _assert_valid_svg(svg)


def test_svg_empty_and_static_only_states_are_valid_xml() -> None:
    _assert_valid_svg(svg_param_breakdown({}))
    _assert_valid_svg(
        svg_roofline_and_chunks([], [], compute_tflops_bf16=100.0, dram_bw_gb_s=1000.0)
    )
    _assert_valid_svg(svg_expert_fanout([]))
    _assert_valid_svg(svg_quant_sqnr_heatmap([]))
    empty_dyn = svg_bloat_and_kv_entropy([], None, lang="zh")
    _assert_valid_svg(empty_dyn)
    assert "静态模式" in empty_dyn
    _assert_valid_svg(svg_pareto_frontiers([]))


def test_manual_html_dynamic_sections_and_bilingual_modes() -> None:
    dossier_en = _sample_dossier(include_activations=True)
    html_en = render_manual_html(dossier_en, lang="en", sections="auto")
    for ch in (
        "CHAPTER 01",
        "CHAPTER 02",
        "CHAPTER 03",
        "CHAPTER 04",
        "CHAPTER 05",
        "CHAPTER 06",
    ):
        assert ch in html_en
    assert "STRENGTH" in html_en
    assert "OVERHEAD" in html_en
    assert "BOTTLENECK" in html_en
    assert "ANOMALY SPOTLIGHT" in html_en
    assert "ANTI-REWARD-HACKING AUDIT" in html_en
    assert "MEASURED_LIVE" in html_en
    assert "STREAMING_SAFETENSORS" in html_en
    assert "UNVERIFIED_PENDING" in html_en
    assert "lumenfold" in html_en
    assert "oMLX" in html_en
    assert "ACCEPTED" in html_en
    assert "REJECTED" in html_en
    assert "counter(page)" in html_en

    # Auto mode omits empty signal_kv_route when activations are absent.
    dossier_zh = _sample_dossier(include_activations=False)
    html_zh_auto = render_manual_html(dossier_zh, lang="zh", sections="auto")
    assert 'lang="zh-CN"' in html_zh_auto
    assert "目录与架构裁决总览" in html_zh_auto
    assert "动态精简" in html_zh_auto
    assert "signal_kv_route" in html_zh_auto
    assert "内部信号动态、层冗余与检索头熵" not in html_zh_auto
    assert "UNVERIFIED_PENDING" in html_zh_auto

    # Explicit 'all' includes every section including signal_kv_route and all exporters.
    html_all = render_manual_html(dossier_zh, lang="en", sections="all")
    assert "splash" in html_all
    assert "mlx-serve" in html_all
    assert "Basalt" in html_all
    assert "Internal Signal Dynamics" in html_all

    # Explicit comma-list honors selection while always keeping anti_cheat_audit.
    html_sub = render_manual_html(dossier_zh, lang="en", sections="anatomy,quant_forensics")
    assert "CHAPTER 01" in html_sub
    assert "CHAPTER 02" in html_sub
    assert "CHAPTER 03" in html_sub
    assert "ANTI-REWARD-HACKING AUDIT" in html_sub
    assert "MOE FANOUT" not in html_sub


def test_render_manual_pdf_produces_multipage_pdf(tmp_path: Path) -> None:
    if find_chrome_binary() is None:
        pytest.skip("Headless Chrome/Chromium binary not installed in this environment")
    dossier = _sample_dossier(include_activations=True)
    out_pdf = tmp_path / "manual_en.pdf"
    pdf_path, html_path = render_manual_pdf(dossier, out_pdf, lang="en")
    assert pdf_path.is_file()
    assert html_path.is_file()
    raw = pdf_path.read_bytes()
    assert raw.startswith(b"%PDF-")
    pages = count_pdf_pages(pdf_path)
    assert pages >= 5, f"Expected >= 5 pages in rendered PDF, got {pages}"
