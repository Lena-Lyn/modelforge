"""Canonical Pydantic v2 schemas shared across ModelForge stages."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

LayerType = Literal["dense", "moe", "gdn", "mla", "attention", "engram"]
VerdictCategory = Literal["brilliance", "bloat", "bottleneck"]
VerdictSeverity = Literal["info", "low", "medium", "high", "critical"]


class HardwareSpec(BaseModel):
    """Calibrated target accelerator or unified-memory hardware profile."""

    name: str
    backend: str
    compute_tflops_bf16: float = Field(gt=0)
    dram_bw_gb_s: float = Field(gt=0)
    slc_or_l2_mb: float = Field(ge=0)
    memory_capacity_gb: float = Field(gt=0)
    wired_limit_gb: float = Field(gt=0)
    supports_fp4: bool = False
    supports_fp8: bool = False
    supports_nax: bool = False
    notes: str = ""


class RooflineMetrics(BaseModel):
    """Hardware-coupled tok=1 decode roofline and memory headroom summary."""

    hardware_name: str
    model_bytes_gb: float
    active_bytes_gb: float
    wired_headroom_gb: float
    wired_overflow_gb: float
    fits_wired: bool
    arithmetic_intensity: float
    ridge_point: float
    bw_tok_s_cap: float
    compute_tok_s_cap: float
    effective_tok_s_cap: float
    is_memory_bound: bool
    kv_fit_ctx_tokens: int
    slc_pressure_ratio: float


class LayerPhysics(BaseModel):
    """Exact per-layer parameter, memory traffic, compute, and KV accounting."""

    layer_idx: int
    layer_type: LayerType
    params: int = Field(ge=0)
    bytes_stored: int = Field(ge=0)
    active_flops_tok1: float = Field(ge=0.0)
    active_bytes_tok1: int = Field(ge=0)
    kv_bytes_per_tok: int = Field(ge=0)
    notes: list[str] = Field(default_factory=list)


class TensorForensic(BaseModel):
    """Streaming weight distribution statistics and analytical SQNR profile."""

    name: str
    layer_idx: int | None = None
    role: str
    dtype: str
    shape: list[int]
    num_bytes: int = Field(ge=0)
    rms: float = Field(ge=0.0)
    kurtosis: float
    max_abs: float = Field(ge=0.0)
    outlier_ratio: float = Field(ge=0.0)
    sqnr_db_by_format: dict[str, float] = Field(default_factory=dict)


class ArchitectureVerdict(BaseModel):
    """Evidence-backed verdict evaluating architectural brilliance, bloat, or bottlenecks."""

    category: VerdictCategory
    title: str
    severity: VerdictSeverity
    evidence_metric: str
    explanation: str
    recommendation: str


class SpeculativeFanoutPoint(BaseModel):
    """Expected MoE expert-activation fanout across speculative draft width M."""

    draft_width: int = Field(ge=1)
    expected_active_experts: float = Field(ge=0.0)
    expert_weight_gb: float = Field(ge=0.0)
    bw_penalty_ratio: float = Field(ge=1.0)


class PrefillChunkPoint(BaseModel):
    """Prefill roofline scaling as chunk size drives MoE tokens-per-expert and tile utilization."""

    chunk_tokens: int = Field(ge=1)
    tokens_per_expert: float = Field(ge=0.0)
    mma_tile_util_pct: float = Field(ge=0.0, le=100.0)
    dram_read_gb: float = Field(ge=0.0)
    compute_tok_s_cap: float = Field(ge=0.0)
    bw_tok_s_cap: float = Field(ge=0.0)
    effective_tok_s_cap: float = Field(ge=0.0)


class ModelAnatomyReport(BaseModel):
    """Complete zero-GPU architectural anatomy and hardware-coupled forensic report."""

    model_id: str
    architecture: str
    total_params: int = Field(ge=0)
    active_params_tok1: int = Field(ge=0)
    total_bytes: int = Field(ge=0)
    engram_bytes: int = Field(ge=0)
    param_breakdown_bytes: dict[str, int] = Field(default_factory=dict)
    kv_bytes_per_tok: int = Field(ge=0)
    kv_gb_by_ctx: dict[str, float] = Field(default_factory=dict)
    active_bytes_tok1: int = Field(ge=0)
    active_flops_tok1: float = Field(ge=0.0)
    hardware_specs: dict[str, HardwareSpec] = Field(default_factory=dict)
    rooflines: dict[str, RooflineMetrics] = Field(default_factory=dict)
    prefill_scaling: list[PrefillChunkPoint] = Field(default_factory=list)
    fanout_curve: list[SpeculativeFanoutPoint] = Field(default_factory=list)
    layers: list[LayerPhysics] = Field(default_factory=list)
    tensor_forensics: list[TensorForensic] = Field(default_factory=list)
    verdicts: list[ArchitectureVerdict] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class AttentionHeadProfile(BaseModel):
    """Per-head attention entropy, sink concentration, and retrieval sensitivity."""

    layer_idx: int
    head_idx: int
    entropy: float = Field(ge=0.0)
    sink_mass: float = Field(ge=0.0, le=1.0)
    retrieval_score: float = Field(ge=0.0, le=1.0)
    recommended_bits: int = Field(ge=2, le=16)
    recommended_window: int | None = None


class MoeRoutingProfile(BaseModel):
    """Per-layer MoE routing entropy, load imbalance, cold fraction, and co-activation."""

    layer_idx: int
    num_experts: int = Field(ge=1)
    top_k: int = Field(ge=1)
    entropy: float = Field(ge=0.0)
    gini: float = Field(ge=0.0, le=1.0)
    cold_expert_frac: float = Field(ge=0.0, le=1.0)
    coactivation_score: float = Field(ge=0.0, le=1.0)


class ActivationForensics(BaseModel):
    """Live forward-pass or endpoint activation telemetry for optimization pillars."""

    layer_cosine_velocity: list[float] = Field(default_factory=list)
    activation_outliers: dict[str, float] = Field(default_factory=dict)
    attention_heads: list[AttentionHeadProfile] = Field(default_factory=list)
    moe_routing: list[MoeRoutingProfile] = Field(default_factory=list)
    probe_backend: str = "none"
    notes: list[str] = Field(default_factory=list)


class OptimizationTrial(BaseModel):
    """Single evaluated candidate across one of the optimization modules."""

    pillar: str
    trial_id: str
    config: dict[str, Any] = Field(default_factory=dict)
    accepted: bool
    verification_mode: Literal["live_measured", "offline_analytical"] = "offline_analytical"
    metrics: dict[str, float] = Field(default_factory=dict)
    reason: str = ""


class ParetoFrontier(BaseModel):
    """Evaluated candidate frontier and selected winning configuration for one pillar."""

    pillar: str
    trials: list[OptimizationTrial] = Field(default_factory=list)
    winning_config: dict[str, Any] = Field(default_factory=dict)
    winning_summary: str = ""


class EngineRecipe(BaseModel):
    """Portable inference engine deployment recipe emitted by ModelForge exporters."""

    engine: str
    model_id: str
    format_version: str = "1.0"
    settings: dict[str, Any] = Field(default_factory=dict)
    artifacts: list[str] = Field(default_factory=list)


class KernelForgeHandoffSpec(BaseModel):
    """Structured YAML campaign handoff bridging ModelForge findings to KernelForge."""

    campaign_name: str
    target_backend: str
    bottleneck_kind: str
    op_name: str
    shapes: list[dict[str, int]] = Field(default_factory=list)
    memory_layout: str
    accuracy_contract: dict[str, Any] = Field(default_factory=dict)
    rationale: str
    campaign_yaml: str


class FullDossier(BaseModel):
    """Unified output container driving reporting, exporters, and KernelForge handoffs."""

    anatomy: ModelAnatomyReport
    activations: ActivationForensics = Field(default_factory=ActivationForensics)
    frontiers: dict[str, ParetoFrontier] = Field(default_factory=dict)
    recipes: dict[str, EngineRecipe] = Field(default_factory=dict)
    handoffs: list[KernelForgeHandoffSpec] = Field(default_factory=list)
    rejected_ledger: list[OptimizationTrial] = Field(default_factory=list)
    generated_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())


__all__ = [
    "ActivationForensics",
    "ArchitectureVerdict",
    "AttentionHeadProfile",
    "EngineRecipe",
    "FullDossier",
    "HardwareSpec",
    "KernelForgeHandoffSpec",
    "LayerPhysics",
    "LayerType",
    "ModelAnatomyReport",
    "MoeRoutingProfile",
    "OptimizationTrial",
    "ParetoFrontier",
    "PrefillChunkPoint",
    "RooflineMetrics",
    "SpeculativeFanoutPoint",
    "TensorForensic",
    "VerdictCategory",
    "VerdictSeverity",
]
