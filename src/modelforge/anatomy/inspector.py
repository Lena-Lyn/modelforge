"""Universal zero-GPU HuggingFace checkpoint inspector and physics analyzer."""

from __future__ import annotations

import json
import math
import re
import struct
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from modelforge.config import load_hardware_profiles
from modelforge.schema import (
    ArchitectureVerdict,
    HardwareSpec,
    LayerPhysics,
    LayerType,
    ModelAnatomyReport,
    PrefillChunkPoint,
    RooflineMetrics,
    SpeculativeFanoutPoint,
    TensorForensic,
)

GIB = float(1024**3)
MIB = float(1024**2)
MAX_HEADER_BYTES = 256 * 1024 * 1024
CTX_LEVELS = (4096, 32768, 131072, 262144, 524288, 1048576)
PREFILL_CHUNKS = (256, 512, 1024, 2048, 4096)
FANOUT_WIDTHS = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32)

_DTYPE_BYTES: dict[str, float] = {
    "BOOL": 1.0,
    "U8": 1.0,
    "I8": 1.0,
    "F8_E4M3": 1.0,
    "F8_E5M2": 1.0,
    "F8_E4M3FN": 1.0,
    "F8_E4M3FNUZ": 1.0,
    "F8_E5M2FNUZ": 1.0,
    "F8_E8M0": 1.0,
    "I16": 2.0,
    "U16": 2.0,
    "F16": 2.0,
    "BF16": 2.0,
    "I32": 4.0,
    "U32": 4.0,
    "F32": 4.0,
    "I64": 8.0,
    "U64": 8.0,
    "F64": 8.0,
    "F4": 0.5,
    "MXF4": 0.5,
    "FP4": 0.5,
}

_LAYER_RE = re.compile(r"(?:^|\.)(?:layers|h|blocks|layer)\.(\d+)(?:\.|$)")


def _tensor_numel(shape: list[int]) -> int:
    if not shape:
        return 1
    out = 1
    for dim in shape:
        out *= max(int(dim), 0)
    return out


def _tensor_nbytes(meta: dict[str, Any]) -> int:
    offsets = meta.get("data_offsets")
    if isinstance(offsets, list) and len(offsets) == 2:
        start, end = int(offsets[0]), int(offsets[1])
        if end >= start:
            return end - start
    dtype = str(meta.get("dtype", "BF16")).upper()
    bpe = _DTYPE_BYTES.get(dtype, 2.0)
    numel = _tensor_numel(meta.get("shape", []))
    return int(math.ceil(numel * bpe))


def read_safetensors_header(path: str | Path) -> dict[str, Any]:
    """Read ONLY the binary JSON header from a .safetensors file (zero weight load)."""
    st_path = Path(path)
    with st_path.open("rb") as fh:
        raw_len = fh.read(8)
        if len(raw_len) != 8:
            raise ValueError(f"Truncated safetensors header length in {st_path}")
        (header_len,) = struct.unpack("<Q", raw_len)
        if header_len == 0 or header_len > MAX_HEADER_BYTES:
            raise ValueError(f"Invalid safetensors header length {header_len} in {st_path}")
        raw_json = fh.read(header_len)
        if len(raw_json) != header_len:
            raise ValueError(f"Truncated safetensors JSON header in {st_path}")
    header = json.loads(raw_json.decode("utf-8"))
    if not isinstance(header, dict):
        raise ValueError(f"Safetensors header must be a JSON object: {st_path}")
    return header


def read_safetensors_headers(
    model_dir: str | Path,
) -> tuple[dict[str, dict[str, Any]], dict[str, str], list[str]]:
    """Aggregate safetensors header metadata across a checkpoint directory.

    Returns ``(tensor_meta, tensor_to_shard, warnings)`` without loading weights.
    """
    root = Path(model_dir)
    warnings: list[str] = []
    index_path = root / "model.safetensors.index.json"
    shard_paths: list[Path] = []

    if index_path.exists():
        index_data = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map = index_data.get("weight_map", {})
        if isinstance(weight_map, dict) and weight_map:
            seen: set[str] = set()
            for shard_name in weight_map.values():
                if shard_name not in seen:
                    seen.add(shard_name)
                    candidate = root / shard_name
                    if candidate.exists():
                        shard_paths.append(candidate)
                    else:
                        warnings.append(f"Indexed shard missing on disk: {shard_name}")
    if not shard_paths:
        shard_paths = sorted(root.glob("*.safetensors"))

    tensor_meta: dict[str, dict[str, Any]] = {}
    tensor_to_shard: dict[str, str] = {}
    for shard in shard_paths:
        try:
            header = read_safetensors_header(shard)
        except Exception as exc:
            warnings.append(f"Failed reading safetensors header {shard.name}: {exc}")
            continue
        for key, value in header.items():
            if key == "__metadata__" or not isinstance(value, dict):
                continue
            tensor_meta[key] = value
            tensor_to_shard[key] = shard.name
    return tensor_meta, tensor_to_shard, warnings


def _classify_tensor(name: str) -> tuple[str, int | None]:
    low = name.lower()
    m = _LAYER_RE.search(low)
    layer_idx = int(m.group(1)) if m else None

    if any(tok in low for tok in ("vision_tower", "visual.", "vision_model", "multi_modal_projector", "vision_encoder", "patch_embed", "merger.")):
        return "vision", layer_idx
    if any(tok in low for tok in ("mtp", "dflash", "draft", "nextn")):
        return "draft", layer_idx
    if any(tok in low for tok in ("engram", "ngram", "hash_table")):
        return "engram", layer_idx
    if "embed_tokens" in low or "wte" in low or "tok_embeddings" in low:
        return "embedding", layer_idx
    if "lm_head" in low or low.endswith("output.weight"):
        return "lm_head", layer_idx
    if any(tok in low for tok in ("shared_expert", "shared_mlp")):
        return "moe_shared", layer_idx
    if any(tok in low for tok in ("mlp.gate.weight", "block_sparse_moe.gate", "router.weight", "router.gate")):
        return "moe_router", layer_idx
    if any(tok in low for tok in ("experts.", ".experts", "w1", "w2", "w3")) and "expert" in low:
        return "moe_routed", layer_idx
    if any(tok in low for tok in ("linear_attn", "gated_delta", "gdn", "in_proj_qkv", "in_proj_z", "a_log", "dt_bias", "conv1d")):
        return "gdn", layer_idx
    if any(tok in low for tok in ("kv_a_proj", "kv_b_proj", "q_a_proj", "q_b_proj", "kv_a_layernorm", "q_a_layernorm")):
        return "mla", layer_idx
    if any(tok in low for tok in ("self_attn", "attn.", "q_proj", "k_proj", "v_proj", "o_proj", "qkv_proj", "attention")):
        return "attention", layer_idx
    if any(tok in low for tok in ("gate_proj", "up_proj", "down_proj", "mlp.", "fc1", "fc2", "feed_forward")):
        return "dense_mlp", layer_idx
    if "norm" in low or "ln_" in low:
        return "norm", layer_idx
    return "other", layer_idx


def _extract_text_config(raw_cfg: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any] | None]:
    vision_cfg = raw_cfg.get("vision_config") if isinstance(raw_cfg.get("vision_config"), dict) else None
    for nested_key in ("text_config", "llm_config", "language_config"):
        sub = raw_cfg.get(nested_key)
        if isinstance(sub, dict):
            merged = dict(raw_cfg)
            merged.update(sub)
            return merged, vision_cfg
    return raw_cfg, vision_cfg


def _infer_dtype_bytes(cfg: dict[str, Any]) -> tuple[float, float]:
    """Return ``(weight_bytes_per_param, kv_bytes_per_elem)`` from config hints."""
    qcfg = cfg.get("quantization_config") or {}
    q_method = str(qcfg.get("quant_method", "")).lower()
    bits = qcfg.get("bits")
    if bits in (2, 3, 4, 8):
        # Include modest scale overhead (~0.125-0.5 bits/param for group quantization).
        w_bytes = (float(bits) + 0.25) / 8.0
    elif "fp4" in q_method or "nvfp4" in q_method or "mxfp4" in q_method:
        w_bytes = 0.5625  # 4-bit payload + E4M3/E8M0 scale per 16/32 elems
    elif "fp8" in q_method or "mxfp8" in q_method:
        w_bytes = 1.03125  # 8-bit payload + scale overhead
    else:
        raw_dtype = str(cfg.get("torch_dtype") or cfg.get("dtype") or "bfloat16").lower()
        if "float32" in raw_dtype or raw_dtype == "fp32":
            w_bytes = 4.0
        elif "float8" in raw_dtype or "fp8" in raw_dtype:
            w_bytes = 1.0
        elif "int8" in raw_dtype:
            w_bytes = 1.0
        else:
            w_bytes = 2.0

    kv_dtype = str(cfg.get("kv_cache_dtype") or "bfloat16").lower()
    if "fp8" in kv_dtype or "f8" in kv_dtype or "int8" in kv_dtype:
        kv_bytes = 1.0
    elif "float32" in kv_dtype:
        kv_bytes = 4.0
    else:
        kv_bytes = 2.0
    return w_bytes, kv_bytes


def _resolve_layer_kinds(cfg: dict[str, Any], num_layers: int) -> list[str]:
    """Determine per-layer attention/mixer kind: ``attention``, ``mla``, or ``gdn``."""
    has_mla = int(cfg.get("kv_lora_rank") or 0) > 0
    default_attn = "mla" if has_mla else "attention"

    raw_types = cfg.get("layer_types")
    if isinstance(raw_types, list) and len(raw_types) == num_layers:
        resolved: list[str] = []
        for entry in raw_types:
            low = str(entry).lower()
            if any(k in low for k in ("linear", "gdn", "delta", "mamba", "ssm", "recurrent")):
                resolved.append("gdn")
            elif "mla" in low or has_mla:
                resolved.append("mla")
            else:
                resolved.append("attention")
        return resolved

    attn_interval = int(cfg.get("full_attention_interval") or 0)
    lin_interval = int(cfg.get("linear_attention_interval") or 0)
    if attn_interval > 1:
        return [
            default_attn if (i + 1) % attn_interval == 0 else "gdn" for i in range(num_layers)
        ]
    if lin_interval > 1:
        return [
            "gdn" if (i + 1) % lin_interval != 0 else default_attn for i in range(num_layers)
        ]
    return [default_attn for _ in range(num_layers)]


def _is_moe_layer(cfg: dict[str, Any], layer_idx: int, num_experts: int) -> bool:
    if num_experts <= 1:
        return False
    first_dense = int(cfg.get("first_k_dense_replace") or 0)
    if layer_idx < first_dense:
        return False
    mlp_only = cfg.get("mlp_only_layers")
    if isinstance(mlp_only, list) and layer_idx in mlp_only:
        return False
    sparse_step = int(cfg.get("decoder_sparse_step") or cfg.get("moe_layer_freq") or 1)
    if sparse_step > 1:
        return (layer_idx + 1) % sparse_step == 0
    return True


def _estimate_vision_params(vision_cfg: dict[str, Any] | None, text_hidden: int) -> int:
    if not vision_cfg:
        return 0
    vh = int(vision_cfg.get("hidden_size") or 0)
    vl = int(vision_cfg.get("num_hidden_layers") or vision_cfg.get("depth") or 0)
    vi = int(vision_cfg.get("intermediate_size") or (4 * vh))
    if vh <= 0 or vl <= 0:
        return 0
    patch = int(vision_cfg.get("patch_size") or 14)
    channels = int(vision_cfg.get("in_channels") or vision_cfg.get("num_channels") or 3)
    patch_embed = channels * patch * patch * vh
    per_layer = 4 * vh * vh + 3 * vh * vi + 2 * vh
    merger = vh * text_hidden * 2 if text_hidden > 0 else vh * vh
    return patch_embed + vl * per_layer + merger


def _compute_fanout_curve(
    num_experts: int,
    top_k: int,
    num_moe_layers: int,
    single_expert_bytes: float,
) -> list[SpeculativeFanoutPoint]:
    points: list[SpeculativeFanoutPoint] = []
    for width in FANOUT_WIDTHS:
        if num_experts > 1 and num_moe_layers > 0 and top_k > 0:
            p_miss = max(0.0, 1.0 - float(top_k) / float(num_experts))
            e_eff = float(num_experts) * (1.0 - (p_miss**width))
            expert_gb = (num_moe_layers * e_eff * single_expert_bytes) / GIB
            penalty = max(1.0, e_eff / float(top_k))
        else:
            e_eff = 1.0
            expert_gb = 0.0
            penalty = 1.0
        points.append(
            SpeculativeFanoutPoint(
                draft_width=width,
                expected_active_experts=round(e_eff, 4),
                expert_weight_gb=round(expert_gb, 5),
                bw_penalty_ratio=round(penalty, 4),
            )
        )
    return points


def _compute_prefill_scaling(
    hw: HardwareSpec,
    num_experts: int,
    top_k: int,
    num_moe_layers: int,
    single_expert_bytes: float,
    non_routed_active_bytes: float,
    active_flops_tok1: float,
) -> list[PrefillChunkPoint]:
    points: list[PrefillChunkPoint] = []
    for chunk in PREFILL_CHUNKS:
        if num_experts > 1 and num_moe_layers > 0 and top_k > 0:
            p_miss = max(0.0, 1.0 - float(top_k) / float(num_experts))
            e_eff = float(num_experts) * (1.0 - (p_miss**chunk))
            tokens_per_expert = (float(chunk) * float(top_k)) / max(e_eff, 1e-6)
            dram_read_bytes = non_routed_active_bytes + num_moe_layers * e_eff * single_expert_bytes
        else:
            tokens_per_expert = float(chunk)
            dram_read_bytes = non_routed_active_bytes
        # 64-row MMA tile fill model: MoE with few tokens/expert suffers steep under-utilization.
        mma_util = min(100.0, max(1.0, 100.0 * (tokens_per_expert / 64.0)))
        dram_read_gb = dram_read_bytes / GIB
        bw_cap = (float(chunk) * hw.dram_bw_gb_s * 1e9) / max(dram_read_bytes, 1.0)
        compute_cap = (hw.compute_tflops_bf16 * 1e12 * (mma_util / 100.0)) / max(
            active_flops_tok1, 1.0
        )
        points.append(
            PrefillChunkPoint(
                chunk_tokens=chunk,
                tokens_per_expert=round(tokens_per_expert, 3),
                mma_tile_util_pct=round(mma_util, 2),
                dram_read_gb=round(dram_read_gb, 4),
                compute_tok_s_cap=round(compute_cap, 2),
                bw_tok_s_cap=round(bw_cap, 2),
                effective_tok_s_cap=round(min(bw_cap, compute_cap), 2),
            )
        )
    return points


def _compute_rooflines(
    hw_specs: dict[str, HardwareSpec],
    total_bytes: int,
    active_bytes_tok1: int,
    active_flops_tok1: float,
    kv_bytes_per_tok: int,
) -> dict[str, RooflineMetrics]:
    rooflines: dict[str, RooflineMetrics] = {}
    model_gb = float(total_bytes) / GIB
    active_gb = float(active_bytes_tok1) / GIB
    active_mb = float(active_bytes_tok1) / MIB
    ai = active_flops_tok1 / max(float(active_bytes_tok1), 1.0)

    for name, hw in hw_specs.items():
        headroom = hw.wired_limit_gb - model_gb
        overflow = max(0.0, model_gb - hw.wired_limit_gb)
        fits = model_gb <= hw.wired_limit_gb
        ridge = (hw.compute_tflops_bf16 * 1e12) / (hw.dram_bw_gb_s * 1e9)
        bw_cap = (hw.dram_bw_gb_s * 1e9) / max(float(active_bytes_tok1), 1.0)
        compute_cap = (hw.compute_tflops_bf16 * 1e12) / max(active_flops_tok1, 1.0)
        if not fits:
            kv_fit = 0
        elif kv_bytes_per_tok > 0:
            kv_fit = int((headroom * GIB) // kv_bytes_per_tok)
        else:
            kv_fit = CTX_LEVELS[-1]
        slc_pressure = active_mb / max(hw.slc_or_l2_mb, 1e-6)
        rooflines[name] = RooflineMetrics(
            hardware_name=name,
            model_bytes_gb=round(model_gb, 4),
            active_bytes_gb=round(active_gb, 4),
            wired_headroom_gb=round(headroom, 4),
            wired_overflow_gb=round(overflow, 4),
            fits_wired=fits,
            arithmetic_intensity=round(ai, 3),
            ridge_point=round(ridge, 3),
            bw_tok_s_cap=round(bw_cap, 2),
            compute_tok_s_cap=round(compute_cap, 2),
            effective_tok_s_cap=round(min(bw_cap, compute_cap), 2),
            is_memory_bound=ai < ridge,
            kv_fit_ctx_tokens=kv_fit,
            slc_pressure_ratio=round(slc_pressure, 2),
        )
    return rooflines


def _build_verdicts(
    *,
    num_layers: int,
    num_experts: int,
    top_k: int,
    gdn_layers: int,
    mla_layers: int,
    draft_layers: int,
    total_params: int,
    active_params_tok1: int,
    total_bytes: int,
    engram_bytes: int,
    kv_bytes_per_tok: int,
    kv_gb_by_ctx: dict[str, float],
    naive_attn_kv_bytes_per_tok: int,
    rooflines: dict[str, RooflineMetrics],
    hw_specs: dict[str, HardwareSpec],
    fanout_curve: list[SpeculativeFanoutPoint],
    prefill_scaling: list[PrefillChunkPoint],
    tensor_forensics: list[TensorForensic],
) -> list[ArchitectureVerdict]:
    verdicts: list[ArchitectureVerdict] = []

    # 1. Wired-memory overflow check per target hardware.
    for hw_name, roof in rooflines.items():
        if not roof.fits_wired:
            hw = hw_specs[hw_name]
            verdicts.append(
                ArchitectureVerdict(
                    category="bloat",
                    title=f"Wired memory overflow on {hw_name}",
                    severity="critical",
                    evidence_metric=(
                        f"{roof.model_bytes_gb:.2f} GiB > {hw.wired_limit_gb:.2f} GiB "
                        f"(+{roof.wired_overflow_gb:.2f} GiB overflow)"
                    ),
                    explanation=(
                        f"Stored checkpoint footprint ({roof.model_bytes_gb:.2f} GiB) exceeds "
                        f"{hw_name} usable memory limit ({hw.wired_limit_gb:.2f} GiB), forcing "
                        "host paging or offload stalls before any KV cache is allocated."
                    ),
                    recommendation=(
                        "Prioritize Engram/cold-expert compression (e.g., 4-bit group quantization) "
                        "and run QuantForge under the exact wired-memory ceiling."
                    ),
                )
            )

    # 2. Engram / N-gram sparsity vs capacity tradeoff.
    if engram_bytes > 0:
        engram_gb = engram_bytes / GIB
        share_pct = 100.0 * engram_bytes / max(total_bytes, 1)
        overflow_any = any(not r.fits_wired for r in rooflines.values())
        verdicts.append(
            ArchitectureVerdict(
                category="brilliance",
                title="Decoupled Engram memory adds capacity without tok=1 FLOP cost",
                severity="info",
                evidence_metric=f"{engram_gb:.2f} GiB ({share_pct:.1f}% of weights)",
                explanation=(
                    "N-gram lookup tables scale factual recall in O(heads) active reads per token "
                    "instead of inflating dense FFN compute."
                ),
                recommendation=(
                    "Keep lookup rows sparse on decode and preserve table precision only if "
                    "wired-memory headroom remains comfortable."
                ),
            )
        )
        if overflow_any or share_pct >= 20.0:
            verdicts.append(
                ArchitectureVerdict(
                    category="bloat",
                    title="Large Engram tables dominate resident memory budget",
                    severity="critical" if overflow_any else "high",
                    evidence_metric=f"{engram_gb:.2f} GiB ({share_pct:.1f}% of stored bytes)",
                    explanation=(
                        "Static Engram tables sit idle for most tokens while consuming substantial "
                        "resident DRAM/VRAM bandwidth headroom that could hold active weights or KV."
                    ),
                    recommendation=(
                        "Compress Engram tables to 4-bit (e.g., MXFP4/INT4_G32) first, or pin cold "
                        "buckets out-of-core if lookup miss latency stays bounded."
                    ),
                )
            )

    # 3. Active-to-total sparsity brilliance (MoE / Engram).
    if total_params > 0 and active_params_tok1 < total_params * 0.35:
        ratio = float(total_params) / max(float(active_params_tok1), 1.0)
        verdicts.append(
            ArchitectureVerdict(
                category="brilliance",
                title="High parameter sparsity keeps tok=1 active compute compact",
                severity="info",
                evidence_metric=f"{ratio:.1f}x total/active ({active_params_tok1 / 1e9:.2f}B active)",
                explanation=(
                    "Only a small fraction of parameters execute per generated token, unlocking "
                    "high capacity-per-watt and competitive single-stream decode ceilings."
                ),
                recommendation=(
                    "Protect active shared layers and attention projections at higher precision "
                    "while aggressively compressing cold routed experts."
                ),
            )
        )

    # 4. Hybrid GDN linear-attention KV savings.
    if gdn_layers > 0 and naive_attn_kv_bytes_per_tok > kv_bytes_per_tok:
        saved_pct = 100.0 * (1.0 - kv_bytes_per_tok / max(naive_attn_kv_bytes_per_tok, 1))
        verdicts.append(
            ArchitectureVerdict(
                category="brilliance",
                title="Hybrid GDN/linear-attention slashes KV cache scaling",
                severity="info",
                evidence_metric=(
                    f"{gdn_layers}/{num_layers} linear layers (-{saved_pct:.1f}% KV/tok)"
                ),
                explanation=(
                    "Recurrent GDN layers replace O(ctx) KV growth with constant-size state, "
                    "extending practical 128K-1M context lengths within fixed memory limits."
                ),
                recommendation=(
                    "Fuse GDN chunk-scan and recurrent state updates in KernelForge and keep "
                    "remaining full-attention layers precision-protected via KVForge."
                ),
            )
        )

    # 5. MLA KV compression brilliance.
    if mla_layers > 0:
        saved_pct = 100.0 * (1.0 - kv_bytes_per_tok / max(naive_attn_kv_bytes_per_tok, 1))
        verdicts.append(
            ArchitectureVerdict(
                category="brilliance",
                title="MLA latent KV compression sharply reduces context footprint",
                severity="info",
                evidence_metric=(
                    f"{mla_layers}/{num_layers} MLA layers ({kv_bytes_per_tok / 1024:.1f} KiB/tok, "
                    f"-{max(saved_pct, 0.0):.1f}%)"
                ),
                explanation=(
                    "Projecting keys/values into a shared latent rank avoids replicating full "
                    "multi-head K/V tensors across long sequences."
                ),
                recommendation=(
                    "Optimize fused compressed-KV unpack/dequant attention kernels to stay "
                    "memory-bandwidth bound rather than scalar-unpack bound."
                ),
            )
        )

    # 6. Speculative MoE expert-fanout penalty.
    if num_experts > 1:
        w8 = next((p for p in fanout_curve if p.draft_width == 8), None)
        if w8 and w8.bw_penalty_ratio >= 3.0:
            verdicts.append(
                ArchitectureVerdict(
                    category="bottleneck",
                    title="Speculative MoE expert fanout multiplies verify-step DRAM reads",
                    severity="high",
                    evidence_metric=(
                        f"M=8 -> {w8.expected_active_experts:.1f}/{num_experts} experts "
                        f"({w8.bw_penalty_ratio:.2f}x vs top-{top_k})"
                    ),
                    explanation=(
                        "Verifying M draft tokens activates distinct experts per token via "
                        "E*(1-(1-k/E)^M), turning sparse decode reads into near-dense DRAM sweeps."
                    ),
                    recommendation=(
                        "Use SpecForge to co-optimize draft tree width M against DRAM bandwidth "
                        "and shortlist/prune low-acceptance branches dynamically."
                    ),
                )
            )

    # 7. Prefill low tokens-per-expert wall.
    if prefill_scaling:
        p256 = prefill_scaling[0]
        if num_experts > 1 and p256.mma_tile_util_pct < 35.0:
            verdicts.append(
                ArchitectureVerdict(
                    category="bottleneck",
                    title="Small prefill chunks starve MoE MMA tiles",
                    severity="high",
                    evidence_metric=(
                        f"chunk={p256.chunk_tokens}: {p256.tokens_per_expert:.1f} tok/expert "
                        f"({p256.mma_tile_util_pct:.1f}% tile util)"
                    ),
                    explanation=(
                        "At small prefill chunks, routed tokens spread thinly across experts while "
                        "forcing nearly all expert weights to stream from DRAM."
                    ),
                    recommendation=(
                        "Increase prefill chunk size to >=1024-4096 tokens and use grouped GEMM "
                        "kernels aligned to the target MMA tile width."
                    ),
                )
            )

    # 8. Long-context KV cache pressure (1M ctx).
    kv_1m_gb = kv_gb_by_ctx.get("1048576", 0.0)
    if kv_bytes_per_tok > 0 and kv_1m_gb > 0:
        tightest_hw = min(rooflines.values(), key=lambda r: r.wired_headroom_gb, default=None)
        if tightest_hw is not None and (
            kv_1m_gb > max(tightest_hw.wired_headroom_gb, 1.0) or kv_1m_gb >= 64.0
        ):
            verdicts.append(
                ArchitectureVerdict(
                    category="bottleneck",
                    title="1M-context KV footprint pressures memory headroom",
                    severity="high",
                    evidence_metric=(
                        f"{kv_1m_gb:.2f} GiB @ 1M ctx ({kv_bytes_per_tok / 1024:.1f} KiB/tok)"
                    ),
                    explanation=(
                        "Full-precision KV cache at 1M tokens consumes substantial resident memory "
                        "and pushes long-context decode into severe bandwidth contention."
                    ),
                    recommendation=(
                        "Run KVForge to protect retrieval/sink heads in BF16/FP8 while compressing "
                        "local heads to 4-bit/2-bit with sliding windows."
                    ),
                )
            )

    # 9. Decode roofline memory-bound diagnosis.
    if rooflines:
        primary = next(iter(rooflines.values()))
        if primary.is_memory_bound:
            ratio = primary.ridge_point / max(primary.arithmetic_intensity, 1e-6)
            verdicts.append(
                ArchitectureVerdict(
                    category="bottleneck",
                    title=f"Single-token decode is bandwidth-bound on {primary.hardware_name}",
                    severity="medium" if ratio < 8.0 else "high",
                    evidence_metric=(
                        f"AI={primary.arithmetic_intensity:.2f} vs ridge={primary.ridge_point:.1f} "
                        f"FLOP/B ({ratio:.1f}x below ridge)"
                    ),
                    explanation=(
                        "tok=1 decode reads active weights once per scalar GEMV, leaving tensor "
                        "cores underutilized while saturating DRAM bandwidth."
                    ),
                    recommendation=(
                        "Target fused quantized matvec kernels, speculative verification, and "
                        "SLC/L2-friendly SoA weight packing."
                    ),
                )
            )

    # 10. Multi-token prediction / DFlash draft head presence.
    if draft_layers > 0:
        verdicts.append(
            ArchitectureVerdict(
                category="brilliance",
                title="Built-in speculative draft head accelerates decode throughput",
                severity="info",
                evidence_metric=f"{draft_layers} native MTP/draft layer(s) detected",
                explanation=(
                    "Native draft layers amortize target-model DRAM reads across multiple "
                    "candidate tokens per verify pass without an external draft checkpoint."
                ),
                recommendation=(
                    "Calibrate adaptive draft width with SpecForge to balance acceptance rate "
                    "against MoE expert-fanout traffic."
                ),
            )
        )

    # 11. Extreme weight outlier verdict from streaming tensor forensics.
    if tensor_forensics:
        worst = max(tensor_forensics, key=lambda t: t.outlier_ratio)
        if worst.outlier_ratio > 12.0 or worst.kurtosis > 30.0:
            verdicts.append(
                ArchitectureVerdict(
                    category="bottleneck",
                    title="Heavy-tailed weight outliers threaten aggressive quantization",
                    severity="high",
                    evidence_metric=(
                        f"{worst.name}: outlier={worst.outlier_ratio:.1f}x RMS, "
                        f"kurtosis={worst.kurtosis:.1f}"
                    ),
                    explanation=(
                        "Extreme weight magnitudes inflate uniform quantization step sizes, "
                        "degrading SQNR sharply below 4 bits unless rotated or protected."
                    ),
                    recommendation=(
                        "Enable Hadamard channel rotation in QuantForge and promote sensitive "
                        "projections (gate/norm/attn) to higher-bit formats."
                    ),
                )
            )

    return verdicts


def inspect_model(
    model_dir: str | Path,
    hardware: str | Iterable[str | Path] | HardwareSpec | dict[str, HardwareSpec] | None = None,
    tensor_forensics: list[TensorForensic] | None = None,
) -> ModelAnatomyReport:
    """Parse HuggingFace config + safetensors headers into a complete anatomy report."""
    root = Path(model_dir)
    config_path = root / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"Checkpoint config.json not found in {root}")

    raw_cfg: dict[str, Any] = json.loads(config_path.read_text(encoding="utf-8"))
    cfg, vision_cfg = _extract_text_config(raw_cfg)
    warnings: list[str] = []

    model_id = str(raw_cfg.get("_name_or_path") or root.name)
    archs = raw_cfg.get("architectures") or cfg.get("architectures") or []
    architecture = str(archs[0]) if archs else str(cfg.get("model_type") or "unknown")

    hidden_size = int(cfg.get("hidden_size") or cfg.get("d_model") or 0)
    num_layers = int(cfg.get("num_hidden_layers") or cfg.get("n_layer") or 0)
    vocab_size = int(cfg.get("vocab_size") or 0)
    if hidden_size <= 0 or num_layers <= 0 or vocab_size <= 0:
        raise ValueError(
            f"Incomplete model dimensions in {config_path}: "
            f"hidden_size={hidden_size}, num_layers={num_layers}, vocab_size={vocab_size}"
        )

    num_q_heads = int(cfg.get("num_attention_heads") or cfg.get("n_head") or 1)
    num_kv_heads = int(cfg.get("num_key_value_heads") or num_q_heads)
    head_dim = int(cfg.get("head_dim") or (hidden_size // max(num_q_heads, 1)))
    intermediate_size = int(cfg.get("intermediate_size") or (4 * hidden_size))
    tie_embeddings = bool(cfg.get("tie_word_embeddings", False))

    # MLA parameters.
    kv_lora_rank = int(cfg.get("kv_lora_rank") or 0)
    q_lora_rank = int(cfg.get("q_lora_rank") or 0)
    qk_nope_head_dim = int(cfg.get("qk_nope_head_dim") or head_dim)
    qk_rope_head_dim = int(cfg.get("qk_rope_head_dim") or 0)
    v_head_dim = int(cfg.get("v_head_dim") or head_dim)

    # GDN / Linear-attention parameters.
    lin_k_heads = int(cfg.get("linear_num_key_heads") or num_kv_heads)
    lin_v_heads = int(cfg.get("linear_num_value_heads") or num_q_heads)
    lin_k_dim = int(cfg.get("linear_key_head_dim") or head_dim)
    lin_v_dim = int(cfg.get("linear_value_head_dim") or head_dim)
    lin_conv_k = int(cfg.get("linear_conv_kernel_dim") or 4)

    # Sliding window hint (for global/hybrid SWA layers).
    sliding_window = cfg.get("sliding_window")
    sliding_window_int = int(sliding_window) if isinstance(sliding_window, int) and sliding_window > 0 else None

    # MoE parameters.
    num_experts = int(
        cfg.get("num_local_experts")
        or cfg.get("num_experts")
        or cfg.get("n_routed_experts")
        or 0
    )
    top_k = int(cfg.get("num_experts_per_tok") or cfg.get("top_k") or (1 if num_experts > 0 else 0))
    moe_inter = int(cfg.get("moe_intermediate_size") or intermediate_size)
    n_shared = int(cfg.get("n_shared_experts") or cfg.get("num_shared_experts") or 0)
    shared_inter = int(cfg.get("shared_expert_intermediate_size") or (n_shared * moe_inter))
    if n_shared == 0 and shared_inter > 0:
        n_shared = 1

    # Engram / N-gram config hints.
    engram_vocab = int(cfg.get("engram_vocab_size") or cfg.get("ngram_vocab_size") or 0)
    engram_dim = int(cfg.get("engram_dim") or cfg.get("engram_hidden_size") or hidden_size)
    engram_heads = int(cfg.get("num_engram_heads") or cfg.get("num_ngram_heads") or 8)
    raw_engram_layers = cfg.get("engram_layers")
    engram_layer_set: set[int] = set()
    if isinstance(raw_engram_layers, list):
        engram_layer_set = {int(x) for x in raw_engram_layers}
    elif isinstance(raw_engram_layers, int) and raw_engram_layers > 0:
        engram_layer_set = set(range(raw_engram_layers))

    # MTP / DFlash draft layers.
    draft_layers = int(
        cfg.get("num_nextn_predict_layers")
        or cfg.get("mtp_layers")
        or cfg.get("num_draft_layers")
        or 0
    )

    w_bytes, kv_elem_bytes = _infer_dtype_bytes(cfg)
    layer_kinds = _resolve_layer_kinds(cfg, num_layers)

    # Read safetensors headers only (never loads weight payloads into RAM).
    st_meta, _, st_warnings = read_safetensors_headers(root)
    warnings.extend(st_warnings)

    header_total_bytes = 0
    header_total_params = 0
    header_engram_bytes = 0
    header_engram_params = 0
    header_breakdown: dict[str, int] = {}
    header_layer_bytes: dict[int, int] = {}
    header_layer_params: dict[int, int] = {}
    header_engram_layers: set[int] = set()

    if st_meta:
        for tname, meta in st_meta.items():
            role, lidx = _classify_tensor(tname)
            nb = _tensor_nbytes(meta)
            np_count = _tensor_numel(meta.get("shape", []))
            header_total_bytes += nb
            header_total_params += np_count
            header_breakdown[role] = header_breakdown.get(role, 0) + nb
            if role == "engram":
                header_engram_bytes += nb
                header_engram_params += np_count
                if lidx is not None:
                    header_engram_layers.add(lidx)
            elif lidx is not None and role not in ("vision", "draft"):
                header_layer_bytes[lidx] = header_layer_bytes.get(lidx, 0) + nb
                header_layer_params[lidx] = header_layer_params.get(lidx, 0) + np_count
        engram_layer_set |= header_engram_layers

    # Build analytical per-layer physics.
    layers: list[LayerPhysics] = []
    breakdown_est: dict[str, int] = {}
    embed_params = vocab_size * hidden_size
    embed_bytes_est = int(math.ceil(embed_params * w_bytes))
    breakdown_est["embedding"] = embed_bytes_est
    if not tie_embeddings:
        breakdown_est["lm_head"] = embed_bytes_est

    active_params_tok1 = hidden_size  # embedding row lookup
    active_bytes_tok1 = int(math.ceil(hidden_size * w_bytes))
    active_flops_tok1 = 0.0
    non_routed_active_bytes = float(active_bytes_tok1)

    # Always read lm_head weights once at tok=1.
    lm_head_params = vocab_size * hidden_size
    lm_head_bytes = int(math.ceil(lm_head_params * w_bytes))
    active_params_tok1 += lm_head_params
    active_bytes_tok1 += lm_head_bytes
    active_flops_tok1 += 2.0 * lm_head_params
    non_routed_active_bytes += float(lm_head_bytes)

    total_params_est = embed_params + (0 if tie_embeddings else lm_head_params)
    engram_bytes_est = 0
    num_moe_layers = 0
    single_expert_params = 0
    gdn_count = 0
    mla_count = 0
    kv_bytes_per_tok = 0
    kv_bytes_by_ctx_acc: dict[int, float] = {ctx: 0.0 for ctx in CTX_LEVELS}
    naive_attn_kv_per_tok = num_layers * 2 * num_kv_heads * head_dim * int(kv_elem_bytes)

    for idx in range(num_layers):
        attn_kind = layer_kinds[idx]
        moe_flag = _is_moe_layer(cfg, idx, num_experts)
        notes: list[str] = []

        # Mixer / attention params & KV.
        layer_kv_per_tok = 0
        attn_window = None
        if attn_kind == "gdn":
            gdn_count += 1
            qkv_dim = 2 * lin_k_heads * lin_k_dim + lin_v_heads * lin_v_dim
            attn_params = (
                hidden_size * qkv_dim  # Q, K, V
                + hidden_size * (lin_v_heads * lin_v_dim)  # output gate z
                + 2 * hidden_size * lin_v_heads  # decay/update a, b
                + qkv_dim * lin_conv_k  # depthwise conv1d
                + (lin_v_heads * lin_v_dim) * hidden_size  # out_proj
            )
            state_mb = (lin_v_heads * lin_k_dim * lin_v_dim * 2) / MIB
            notes.append(f"GDN recurrent state={state_mb:.2f} MiB (constant in ctx)")
            attn_active_params = attn_params
            attn_role = "gdn"
        elif attn_kind == "mla":
            mla_count += 1
            if q_lora_rank > 0:
                q_params = hidden_size * q_lora_rank + q_lora_rank * num_q_heads * (
                    qk_nope_head_dim + qk_rope_head_dim
                )
            else:
                q_params = hidden_size * num_q_heads * (qk_nope_head_dim + qk_rope_head_dim)
            kv_down_params = hidden_size * (kv_lora_rank + qk_rope_head_dim)
            kv_up_params = kv_lora_rank * num_q_heads * (qk_nope_head_dim + v_head_dim)
            o_params = (num_q_heads * v_head_dim) * hidden_size
            attn_params = q_params + kv_down_params + kv_up_params + o_params
            layer_kv_per_tok = int((kv_lora_rank + qk_rope_head_dim) * kv_elem_bytes)
            notes.append(f"MLA latent rank={kv_lora_rank}, rope_dim={qk_rope_head_dim}")
            attn_active_params = attn_params
            attn_role = "mla"
        else:
            q_params = hidden_size * (num_q_heads * head_dim)
            k_params = hidden_size * (num_kv_heads * head_dim)
            v_params = hidden_size * (num_kv_heads * head_dim)
            o_params = (num_q_heads * head_dim) * hidden_size
            attn_params = q_params + k_params + v_params + o_params
            layer_kv_per_tok = int(2 * num_kv_heads * head_dim * kv_elem_bytes)
            raw_types = cfg.get("layer_types")
            if (
                sliding_window_int
                and isinstance(raw_types, list)
                and idx < len(raw_types)
                and "sliding" in str(raw_types[idx]).lower()
            ):
                attn_window = sliding_window_int
                notes.append(f"SWA sliding_window={sliding_window_int}")
            attn_active_params = attn_params
            attn_role = "attention"

        # FFN / MoE params.
        if moe_flag:
            num_moe_layers += 1
            router_params = hidden_size * num_experts
            exp_params = 3 * hidden_size * moe_inter
            single_expert_params = exp_params
            routed_params = num_experts * exp_params
            active_routed_params = top_k * exp_params
            shared_params = 3 * hidden_size * shared_inter if shared_inter > 0 else 0
            ffn_params = router_params + routed_params + shared_params
            ffn_active_params = router_params + active_routed_params + shared_params
            non_routed_layer_params = attn_active_params + router_params + shared_params + 2 * hidden_size
            layer_type: LayerType = "moe"
            notes.append(f"MoE E={num_experts}, top_k={top_k}, shared={n_shared}")
            breakdown_est["moe_router"] = breakdown_est.get("moe_router", 0) + int(
                math.ceil(router_params * w_bytes)
            )
            breakdown_est["moe_routed"] = breakdown_est.get("moe_routed", 0) + int(
                math.ceil(routed_params * w_bytes)
            )
            if shared_params:
                breakdown_est["moe_shared"] = breakdown_est.get("moe_shared", 0) + int(
                    math.ceil(shared_params * w_bytes)
                )
        else:
            ffn_params = 3 * hidden_size * intermediate_size
            ffn_active_params = ffn_params
            non_routed_layer_params = attn_active_params + ffn_active_params + 2 * hidden_size
            if attn_kind == "gdn":
                layer_type = "gdn"
            elif attn_kind == "mla":
                layer_type = "mla"
            else:
                layer_type = "dense"
            breakdown_est["dense_mlp"] = breakdown_est.get("dense_mlp", 0) + int(
                math.ceil(ffn_params * w_bytes)
            )

        norm_params = 2 * hidden_size
        layer_params_est = attn_params + ffn_params + norm_params
        layer_active_params = attn_active_params + ffn_active_params + norm_params
        layer_bytes_est = int(math.ceil(layer_params_est * w_bytes))

        breakdown_est[attn_role] = breakdown_est.get(attn_role, 0) + int(
            math.ceil(attn_params * w_bytes)
        )
        breakdown_est["norm"] = breakdown_est.get("norm", 0) + int(
            math.ceil(norm_params * w_bytes)
        )

        # Reconcile actual byte footprint from safetensors headers when available.
        layer_bytes = header_layer_bytes.get(idx, layer_bytes_est)
        layer_params = layer_params_est
        effective_layer_bpe = (
            float(layer_bytes) / max(float(layer_params), 1.0)
            if idx in header_layer_bytes and layer_params > 0
            else w_bytes
        )
        layer_active_bytes = int(math.ceil(layer_active_params * effective_layer_bpe))
        layer_active_flops = 2.0 * float(layer_active_params)

        non_routed_active_bytes += float(non_routed_layer_params) * effective_layer_bpe
        total_params_est += layer_params_est
        active_params_tok1 += layer_active_params
        active_bytes_tok1 += layer_active_bytes
        active_flops_tok1 += layer_active_flops
        kv_bytes_per_tok += layer_kv_per_tok
        for ctx in CTX_LEVELS:
            eff_ctx = min(ctx, attn_window) if attn_window is not None else ctx
            kv_bytes_by_ctx_acc[ctx] += float(layer_kv_per_tok * eff_ctx)

        layers.append(
            LayerPhysics(
                layer_idx=idx,
                layer_type=layer_type,
                params=layer_params,
                bytes_stored=layer_bytes,
                active_flops_tok1=layer_active_flops,
                active_bytes_tok1=layer_active_bytes,
                kv_bytes_per_tok=layer_kv_per_tok,
                notes=notes,
            )
        )

    # Engram tables (either from config or detected in safetensors headers).
    if engram_vocab > 0 and engram_dim > 0:
        n_engram_tables = max(len(engram_layer_set), 1)
        engram_params_est = n_engram_tables * engram_vocab * engram_dim
        engram_bytes_est = int(math.ceil(engram_params_est * w_bytes))
        total_params_est += engram_params_est
        breakdown_est["engram"] = engram_bytes_est
        for el_idx in sorted(engram_layer_set) or [num_layers]:
            table_params = engram_vocab * engram_dim
            table_bytes = int(math.ceil(table_params * w_bytes))
            active_e_params = engram_heads * engram_dim
            active_e_bytes = int(math.ceil(active_e_params * w_bytes))
            active_params_tok1 += active_e_params
            active_bytes_tok1 += active_e_bytes
            active_flops_tok1 += 2.0 * active_e_params
            non_routed_active_bytes += float(active_e_bytes)
            layers.append(
                LayerPhysics(
                    layer_idx=el_idx,
                    layer_type="engram",
                    params=table_params,
                    bytes_stored=table_bytes,
                    active_flops_tok1=2.0 * active_e_params,
                    active_bytes_tok1=active_e_bytes,
                    kv_bytes_per_tok=0,
                    notes=[f"Engram N-gram table ({engram_vocab}x{engram_dim}, {engram_heads} active lookups/tok)"],
                )
            )
    elif header_engram_bytes > 0:
        total_params_est += header_engram_params
        engram_bytes_est = header_engram_bytes
        breakdown_est["engram"] = header_engram_bytes
        active_e_params = engram_heads * engram_dim
        active_e_bytes = int(math.ceil(active_e_params * w_bytes))
        active_params_tok1 += active_e_params
        active_bytes_tok1 += active_e_bytes
        non_routed_active_bytes += float(active_e_bytes)
        layers.append(
            LayerPhysics(
                layer_idx=num_layers,
                layer_type="engram",
                params=header_engram_params,
                bytes_stored=header_engram_bytes,
                active_flops_tok1=2.0 * active_e_params,
                active_bytes_tok1=active_e_bytes,
                kv_bytes_per_tok=0,
                notes=["Engram/N-gram lookup table detected from safetensors headers"],
            )
        )

    # Vision encoder accounting (stored footprint only, not text tok=1 decode).
    vision_params = _estimate_vision_params(vision_cfg, hidden_size)
    if vision_params > 0:
        total_params_est += vision_params
        breakdown_est["vision"] = int(math.ceil(vision_params * w_bytes))

    # Native speculative draft / MTP layers accounting.
    if draft_layers > 0:
        draft_per_layer = 4 * hidden_size * hidden_size + 3 * hidden_size * intermediate_size
        draft_params = draft_layers * draft_per_layer
        total_params_est += draft_params
        breakdown_est["draft"] = int(math.ceil(draft_params * w_bytes))

    # Reconcile totals against real safetensors headers when available.
    q_report = (raw_cfg.get("quantization_config") or {}).get("quantization_report") or {}
    logical_from_report = 0
    if isinstance(q_report, dict):
        for sec in ("remaining_weights", "engram"):
            s_obj = q_report.get(sec)
            if isinstance(s_obj, dict) and isinstance(s_obj.get("logical_parameters"), (int, float)):
                logical_from_report += int(s_obj["logical_parameters"])
    if st_meta:
        total_bytes = header_total_bytes
        engram_bytes = header_engram_bytes
        if logical_from_report > 0:
            total_params = logical_from_report
        elif header_total_params > 0 and total_params_est > header_total_params * 1.35:
            # Packed U8/INT4 tensors undercount logical parameters in raw headers.
            total_params = total_params_est
            warnings.append(
                "Packed quantized tensors detected; using analytical logical parameter count "
                f"({total_params / 1e9:.2f}B) instead of raw packed element count ({header_total_params / 1e9:.2f}B)."
            )
        else:
            total_params = header_total_params if header_total_params > 0 else total_params_est
        param_breakdown_bytes = dict(sorted(header_breakdown.items()))
        est_bytes_sum = sum(breakdown_est.values())
        if est_bytes_sum > 0 and abs(total_bytes - est_bytes_sum) / est_bytes_sum > 0.20:
            warnings.append(
                f"Safetensors header bytes ({total_bytes / GIB:.2f} GiB) differ from analytical "
                f"config estimate ({est_bytes_sum / GIB:.2f} GiB); using header totals."
            )
    else:
        total_bytes = sum(breakdown_est.values())
        engram_bytes = engram_bytes_est
        total_params = total_params_est
        param_breakdown_bytes = dict(sorted(breakdown_est.items()))
        warnings.append("No .safetensors files found; metrics derived analytically from config.json.")

    if isinstance(hardware, HardwareSpec):
        hw_specs = {hardware.name: hardware.model_copy(deep=True)}
    elif isinstance(hardware, dict):
        hw_specs = {k: v.model_copy(deep=True) for k, v in hardware.items()}
    else:
        hw_specs = load_hardware_profiles(hardware)

    effective_global_bpe = (
        float(total_bytes) / max(float(total_params), 1.0) if total_params > 0 else w_bytes
    )
    single_expert_bytes = float(single_expert_params) * effective_global_bpe

    kv_gb_by_ctx = {str(ctx): round(kv_bytes_by_ctx_acc[ctx] / GIB, 4) for ctx in CTX_LEVELS}
    rooflines = _compute_rooflines(
        hw_specs=hw_specs,
        total_bytes=total_bytes,
        active_bytes_tok1=active_bytes_tok1,
        active_flops_tok1=active_flops_tok1,
        kv_bytes_per_tok=kv_bytes_per_tok,
    )
    primary_hw = next(iter(hw_specs.values()))
    prefill_scaling = _compute_prefill_scaling(
        hw=primary_hw,
        num_experts=num_experts,
        top_k=top_k,
        num_moe_layers=num_moe_layers,
        single_expert_bytes=single_expert_bytes,
        non_routed_active_bytes=non_routed_active_bytes,
        active_flops_tok1=active_flops_tok1,
    )
    fanout_curve = _compute_fanout_curve(
        num_experts=num_experts,
        top_k=top_k,
        num_moe_layers=num_moe_layers,
        single_expert_bytes=single_expert_bytes,
    )

    forensics = list(tensor_forensics) if tensor_forensics else []
    verdicts = _build_verdicts(
        num_layers=num_layers,
        num_experts=num_experts,
        top_k=top_k,
        gdn_layers=gdn_count,
        mla_layers=mla_count,
        draft_layers=draft_layers,
        total_params=total_params,
        active_params_tok1=active_params_tok1,
        total_bytes=total_bytes,
        engram_bytes=engram_bytes,
        kv_bytes_per_tok=kv_bytes_per_tok,
        kv_gb_by_ctx=kv_gb_by_ctx,
        naive_attn_kv_bytes_per_tok=naive_attn_kv_per_tok,
        rooflines=rooflines,
        hw_specs=hw_specs,
        fanout_curve=fanout_curve,
        prefill_scaling=prefill_scaling,
        tensor_forensics=forensics,
    )

    return ModelAnatomyReport(
        model_id=model_id,
        architecture=architecture,
        total_params=total_params,
        active_params_tok1=active_params_tok1,
        total_bytes=total_bytes,
        engram_bytes=engram_bytes,
        param_breakdown_bytes=param_breakdown_bytes,
        kv_bytes_per_tok=kv_bytes_per_tok,
        kv_gb_by_ctx=kv_gb_by_ctx,
        active_bytes_tok1=active_bytes_tok1,
        active_flops_tok1=active_flops_tok1,
        hardware_specs=hw_specs,
        rooflines=rooflines,
        prefill_scaling=prefill_scaling,
        fanout_curve=fanout_curve,
        layers=layers,
        tensor_forensics=forensics,
        verdicts=verdicts,
        warnings=warnings,
    )


__all__ = [
    "CTX_LEVELS",
    "FANOUT_WIDTHS",
    "PREFILL_CHUNKS",
    "inspect_model",
    "read_safetensors_header",
    "read_safetensors_headers",
]
