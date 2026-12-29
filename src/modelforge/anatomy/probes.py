"""Streaming safetensors weight forensics and live activation probe backends."""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from safetensors import safe_open

from modelforge.anatomy.inspector import (
    _classify_tensor,
    _tensor_nbytes,
    _tensor_numel,
    read_safetensors_header,
)
from modelforge.schema import (
    ActivationForensics,
    AttentionHeadProfile,
    MoeRoutingProfile,
    TensorForensic,
)

# Signed E2M1 magnitude palette for OCP MXFP4 / NVIDIA NVFP4.
_E2M1_LEVELS = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)

# Precomputed FP8 E4M3FN lookup table (256 codes -> float32 magnitudes for codes 0..126).
def _build_fp8_e4m3_magnitudes() -> np.ndarray:
    vals = []
    for code in range(127):  # 127 is NaN in E4M3FN
        exp = (code >> 3) & 0x0F
        man = code & 0x07
        if exp == 0:
            v = (man / 8.0) * (2.0**-6)
        else:
            v = (1.0 + man / 8.0) * (2.0 ** (exp - 7))
        vals.append(v)
    return np.array(vals, dtype=np.float32)


_FP8_E4M3_POS = _build_fp8_e4m3_magnitudes()
_FP8_E4M3_MAX = float(_FP8_E4M3_POS[-1])  # 448.0


def _sqnr_db(orig: np.ndarray, recon: np.ndarray) -> float:
    sig = float(np.sum(orig.astype(np.float64) ** 2))
    if sig <= 0.0:
        return 0.0
    err = float(np.sum((orig.astype(np.float64) - recon.astype(np.float64)) ** 2))
    if err <= 1e-24:
        return 99.0
    return float(max(-20.0, min(99.0, 10.0 * math.log10(sig / err))))


def _quantize_fp8_e4m3(x: np.ndarray) -> np.ndarray:
    amax = float(np.max(np.abs(x)))
    if amax <= 0.0:
        return np.zeros_like(x)
    scale = amax / _FP8_E4M3_MAX
    scaled = np.abs(x) / scale
    idx = np.searchsorted(_FP8_E4M3_POS, scaled, side="left")
    idx_lo = np.clip(idx - 1, 0, len(_FP8_E4M3_POS) - 1)
    idx_hi = np.clip(idx, 0, len(_FP8_E4M3_POS) - 1)
    lo_val = _FP8_E4M3_POS[idx_lo]
    hi_val = _FP8_E4M3_POS[idx_hi]
    chosen = np.where((scaled - lo_val) <= (hi_val - scaled), lo_val, hi_val)
    return np.sign(x) * chosen * scale


def _quantize_e2m1(vals: np.ndarray) -> np.ndarray:
    mag = np.abs(vals)
    idx = np.searchsorted(_E2M1_LEVELS, mag, side="left")
    idx_lo = np.clip(idx - 1, 0, len(_E2M1_LEVELS) - 1)
    idx_hi = np.clip(idx, 0, len(_E2M1_LEVELS) - 1)
    lo_val = _E2M1_LEVELS[idx_lo]
    hi_val = _E2M1_LEVELS[idx_hi]
    chosen = np.where((mag - lo_val) <= (hi_val - mag), lo_val, hi_val)
    return np.sign(vals) * chosen


def _pad_blocks(x: np.ndarray, block_size: int) -> tuple[np.ndarray, int]:
    n = x.size
    rem = n % block_size
    if rem == 0:
        return x.reshape(-1, block_size), n
    pad = block_size - rem
    padded = np.concatenate([x, np.zeros(pad, dtype=np.float32)])
    return padded.reshape(-1, block_size), n


def _quantize_mxfp4(x: np.ndarray, block_size: int = 32) -> np.ndarray:
    blocks, n = _pad_blocks(x, block_size)
    amax = np.max(np.abs(blocks), axis=1, keepdims=True)
    safe_amax = np.where(amax > 0.0, amax, 1.0)
    # Power-of-two E8M0 shared exponent scale matching OCP MXFP4 (max E2M1 = 6.0).
    exp = np.ceil(np.log2(safe_amax / 6.0))
    scale = np.where(amax > 0.0, np.power(2.0, np.clip(exp, -126.0, 127.0)), 1.0).astype(
        np.float32
    )
    q = _quantize_e2m1(blocks / scale)
    recon = (q * scale).reshape(-1)[:n]
    return recon


def _quantize_nvfp4(x: np.ndarray, block_size: int = 16) -> np.ndarray:
    global_amax = float(np.max(np.abs(x)))
    if global_amax <= 0.0:
        return np.zeros_like(x)
    # Two-level NVFP4 scaling: global FP32 factor + per-16-element FP8 E4M3 scale.
    global_scale = global_amax / (6.0 * _FP8_E4M3_MAX)
    blocks, n = _pad_blocks(x, block_size)
    block_amax = np.max(np.abs(blocks), axis=1, keepdims=True)
    raw_block_scale = block_amax / (6.0 * max(global_scale, 1e-30))
    q_block_scale = _quantize_fp8_e4m3(raw_block_scale.reshape(-1)).reshape(-1, 1)
    eff_scale = np.where(q_block_scale > 0.0, q_block_scale * global_scale, 1.0).astype(np.float32)
    q = np.where(block_amax > 0.0, _quantize_e2m1(blocks / eff_scale), 0.0)
    return (q * eff_scale).reshape(-1)[:n]


def _quantize_int_group(
    x: np.ndarray, bits: int, group_size: int, symmetric: bool = True
) -> np.ndarray:
    blocks, n = _pad_blocks(x, group_size)
    amax = np.max(np.abs(blocks), axis=1, keepdims=True)
    if symmetric and bits >= 3:
        qmax = float((1 << (bits - 1)) - 1)  # INT4: [-7..7], INT3: [-3..3]
        scale = np.where(amax > 0.0, amax / qmax, 1.0).astype(np.float32)
        q = np.clip(np.round(blocks / scale), -qmax, qmax)
        return (q * scale).reshape(-1)[:n]
    # 2-bit symmetric 4-level midpoint quantizer {-1.5, -0.5, 0.5, 1.5} utilizes all 4 codes.
    levels = np.array([-1.5, -0.5, 0.5, 1.5], dtype=np.float32)
    scale = np.where(amax > 0.0, amax / 1.5, 1.0).astype(np.float32)
    normed = blocks / scale
    idx = np.argmin(np.abs(normed[..., None] - levels), axis=-1)
    recon = (levels[idx] * scale).reshape(-1)[:n]
    return recon


def compute_sqnr_db_by_format(values: np.ndarray) -> dict[str, float]:
    """Compute analytical SQNR (dB) across standard inference quantization formats."""
    x = np.asarray(values, dtype=np.float32).reshape(-1)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return {}
    return {
        "FP8_E4M3": round(_sqnr_db(x, _quantize_fp8_e4m3(x)), 2),
        "MXFP4": round(_sqnr_db(x, _quantize_mxfp4(x, block_size=32)), 2),
        "NVFP4": round(_sqnr_db(x, _quantize_nvfp4(x, block_size=16)), 2),
        "INT4_G64": round(_sqnr_db(x, _quantize_int_group(x, bits=4, group_size=64)), 2),
        "INT4_G32": round(_sqnr_db(x, _quantize_int_group(x, bits=4, group_size=32)), 2),
        "INT3_G32": round(_sqnr_db(x, _quantize_int_group(x, bits=3, group_size=32)), 2),
        "INT2_G32": round(_sqnr_db(x, _quantize_int_group(x, bits=2, group_size=32)), 2),
    }


def _decode_raw_bytes_to_f32(raw: bytes, dtype: str) -> np.ndarray:
    dt = dtype.upper()
    if dt == "BF16":
        u16 = np.frombuffer(raw, dtype=np.uint16)
        u32 = u16.astype(np.uint32) << 16
        return u32.view(np.float32)
    if dt == "F16":
        return np.frombuffer(raw, dtype=np.float16).astype(np.float32)
    if dt == "F32":
        return np.frombuffer(raw, dtype=np.float32)
    if dt == "F64":
        return np.frombuffer(raw, dtype=np.float64).astype(np.float32)
    if dt in ("F8_E4M3", "F8_E4M3FN"):
        u8 = np.frombuffer(raw, dtype=np.uint8)
        sign = np.where((u8 & 0x80) != 0, -1.0, 1.0).astype(np.float32)
        mag_code = np.clip(u8 & 0x7F, 0, len(_FP8_E4M3_POS) - 1)
        return sign * _FP8_E4M3_POS[mag_code]
    if dt in ("F8_E5M2", "F8_E5M2FNUZ"):
        u8 = np.frombuffer(raw, dtype=np.uint8)
        sign = np.where((u8 & 0x80) != 0, -1.0, 1.0).astype(np.float32)
        exp = (u8 >> 2) & 0x1F
        man = u8 & 0x03
        mag = np.where(
            exp == 0,
            (man.astype(np.float32) / 4.0) * (2.0**-14),
            (1.0 + man.astype(np.float32) / 4.0) * np.power(2.0, exp.astype(np.float32) - 15.0),
        )
        mag = np.where(exp == 31, 0.0, mag)
        return (sign * mag).astype(np.float32)
    if dt == "I8":
        return np.frombuffer(raw, dtype=np.int8).astype(np.float32)
    if dt == "U8":
        # Treat packed uint8 bytes as centered values when scales are absent.
        return np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0
    if dt == "I32":
        return np.frombuffer(raw, dtype=np.int32).astype(np.float32)
    if dt == "U32":
        return np.frombuffer(raw, dtype=np.uint32).astype(np.float32)
    if dt == "I16":
        return np.frombuffer(raw, dtype=np.int16).astype(np.float32)
    if dt == "BOOL":
        return np.frombuffer(raw, dtype=np.bool_).astype(np.float32)
    return np.frombuffer(raw, dtype=np.uint8).astype(np.float32)


def _sample_tensor_from_file(
    shard_path: Path,
    header_len: int,
    meta: dict[str, Any],
    sample_elems: int,
) -> np.ndarray:
    """Read at most ``sample_elems`` strided chunks directly from disk offset."""
    dtype = str(meta.get("dtype", "BF16")).upper()
    offsets = meta.get("data_offsets", [0, 0])
    start, end = int(offsets[0]), int(offsets[1])
    total_bytes = max(0, end - start)
    data_base = 8 + header_len + start

    elem_size = {
        "BF16": 2,
        "F16": 2,
        "I16": 2,
        "U16": 2,
        "F32": 4,
        "I32": 4,
        "U32": 4,
        "F64": 8,
        "I64": 8,
        "U64": 8,
    }.get(dtype, 1)

    total_elems = total_bytes // elem_size
    if total_elems <= 0:
        return np.empty(0, dtype=np.float32)

    with shard_path.open("rb") as fh:
        if total_elems <= sample_elems:
            fh.seek(data_base)
            raw = fh.read(total_elems * elem_size)
            return _decode_raw_bytes_to_f32(raw, dtype)

        # Sample evenly spaced contiguous windows to capture both early/late rows & preserve blocks.
        num_windows = 8
        win_elems = max(32, (sample_elems // num_windows // 32) * 32)
        if win_elems <= 0:
            win_elems = sample_elems
        max_pos = max(0, total_elems - win_elems)
        chunks: list[bytes] = []
        for i in range(num_windows):
            pos_elem = int(round((max_pos * i) / max(num_windows - 1, 1)))
            fh.seek(data_base + pos_elem * elem_size)
            chunks.append(fh.read(win_elems * elem_size))
        return _decode_raw_bytes_to_f32(b"".join(chunks), dtype)


def _discover_shards(root: Path, max_shards: int | None) -> list[Path]:
    index_path = root / "model.safetensors.index.json"
    shards: list[Path] = []
    if index_path.exists():
        data = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map = data.get("weight_map", {})
        seen: set[str] = set()
        for shard_name in weight_map.values():
            if shard_name not in seen:
                seen.add(shard_name)
                p = root / shard_name
                if p.exists():
                    shards.append(p)
    if not shards:
        shards = sorted(root.glob("*.safetensors"))
    if max_shards is not None and max_shards > 0:
        shards = shards[:max_shards]
    return shards


def _is_quant_weight_candidate(name: str, shape: list[int], dtype: str) -> bool:
    low = name.lower()
    if any(skip in low for skip in ("scale", "zero_point", "bias", "norm", "inv_freq")):
        return False
    if dtype.upper() in ("I64", "U64", "BOOL"):
        return False
    return _tensor_numel(shape) >= 64


def probe_safetensors_weights(
    model_dir: str | Path,
    max_shards: int | None = None,
    sample_elems: int = 262144,
    include_sqnr: bool = True,
) -> list[TensorForensic]:
    """Stream safetensors shards with zero GPU memory to gather distribution & SQNR stats."""
    root = Path(model_dir)
    if root.is_file() and root.suffix == ".safetensors":
        shards = [root]
    else:
        shards = _discover_shards(root, max_shards=max_shards)

    forensics: list[TensorForensic] = []
    for shard in shards:
        with shard.open("rb") as fh:
            raw_len = fh.read(8)
            if len(raw_len) != 8:
                continue
            (header_len,) = struct.unpack("<Q", raw_len)
        header = read_safetensors_header(shard)

        # Open safe_open handle for native-numpy dtypes while using offset-seek for BF16/F8/large tensors.
        with safe_open(str(shard), framework="numpy", device="cpu") as sf:
            for name, meta in header.items():
                if name == "__metadata__" or not isinstance(meta, dict):
                    continue
                shape = [int(d) for d in meta.get("shape", [])]
                dtype = str(meta.get("dtype", "BF16")).upper()
                num_bytes = _tensor_nbytes(meta)
                if not _is_quant_weight_candidate(name, shape, dtype):
                    continue

                numel = _tensor_numel(shape)
                try:
                    if dtype in ("F16", "F32", "F64", "I8", "U8", "I16", "U16", "I32", "U32") and numel <= sample_elems:
                        arr = np.asarray(sf.get_tensor(name), dtype=np.float32).reshape(-1)
                    else:
                        arr = _sample_tensor_from_file(shard, header_len, meta, sample_elems)
                except Exception:
                    arr = _sample_tensor_from_file(shard, header_len, meta, sample_elems)

                finite = arr[np.isfinite(arr)]
                if finite.size == 0:
                    continue
                if dtype == "U8" and numel <= sample_elems:
                    # Center uint8 values if loaded via safe_open so stats are symmetric.
                    finite = finite - 128.0

                rms = float(np.sqrt(np.mean(finite.astype(np.float64) ** 2)))
                mean = float(np.mean(finite.astype(np.float64)))
                centered = finite.astype(np.float64) - mean
                var = float(np.mean(centered**2))
                kurtosis = float(np.mean(centered**4) / (var**2)) if var > 1e-24 else 0.0
                max_abs = float(np.max(np.abs(finite)))
                outlier_ratio = float(max_abs / max(rms, 1e-12))

                role, layer_idx = _classify_tensor(name)
                sqnr_map = compute_sqnr_db_by_format(finite) if include_sqnr else {}

                forensics.append(
                    TensorForensic(
                        name=name,
                        layer_idx=layer_idx,
                        role=role,
                        dtype=dtype,
                        shape=shape,
                        num_bytes=num_bytes,
                        rms=round(rms, 6),
                        kurtosis=round(kurtosis, 4),
                        max_abs=round(max_abs, 6),
                        outlier_ratio=round(outlier_ratio, 4),
                        sqnr_db_by_format=sqnr_map,
                    )
                )
    return forensics


def _default_prompts() -> list[str]:
    return [
        "Explain why single-token transformer decode is usually memory-bandwidth bound.",
        "Derive the expected number of distinct MoE experts activated by M tokens.",
        "Summarize how sliding-window attention trades memory against long-range recall.",
    ]


def _cosine_velocity(layer_hidden: list[np.ndarray]) -> list[float]:
    velocities: list[float] = []
    for idx in range(len(layer_hidden) - 1):
        a = layer_hidden[idx].reshape(-1).astype(np.float64)
        b = layer_hidden[idx + 1].reshape(-1).astype(np.float64)
        denom = float(np.linalg.norm(a) * np.linalg.norm(b))
        cos = float(np.dot(a, b) / denom) if denom > 1e-12 else 1.0
        velocities.append(round(max(0.0, min(2.0, 1.0 - cos)), 6))
    return velocities


def _profile_attention_matrix(
    attn: np.ndarray, layer_idx: int
) -> list[AttentionHeadProfile]:
    """Compute entropy, sink mass, and retrieval proxy from ``[heads, seq, seq]``."""
    profiles: list[AttentionHeadProfile] = []
    if attn.ndim != 3:
        return profiles
    num_heads, seq_len, _ = attn.shape
    for h in range(num_heads):
        row = np.clip(attn[h, -1, :].astype(np.float64), 0.0, 1.0)
        total = float(np.sum(row))
        if total > 0.0:
            row = row / total
        eps = 1e-12
        entropy = float(-np.sum(row * np.log(row + eps)))
        max_ent = math.log(max(seq_len, 2))
        norm_ent = min(1.0, entropy / max(max_ent, 1e-6))
        sink_mass = float(np.sum(row[: min(4, seq_len)]))
        # Mid-context mass peaking away from sink and immediate local window signals retrieval.
        local_start = max(0, seq_len - 16)
        mid_probs = row[min(4, seq_len) : local_start]
        retrieval = float(np.max(mid_probs)) if mid_probs.size > 0 else float(np.max(row))
        retrieval = max(0.0, min(1.0, retrieval))

        if retrieval >= 0.35 or sink_mass >= 0.45:
            rec_bits, rec_window = 16, None
        elif norm_ent >= 0.65:
            rec_bits, rec_window = 8, None
        elif norm_ent >= 0.35:
            rec_bits, rec_window = 4, 4096
        else:
            rec_bits, rec_window = 2, 1024

        profiles.append(
            AttentionHeadProfile(
                layer_idx=layer_idx,
                head_idx=h,
                entropy=round(entropy, 5),
                sink_mass=round(max(0.0, min(1.0, sink_mass)), 5),
                retrieval_score=round(retrieval, 5),
                recommended_bits=rec_bits,
                recommended_window=rec_window,
            )
        )
    return profiles


def _gini(values: np.ndarray) -> float:
    x = np.sort(np.maximum(values.astype(np.float64), 0.0))
    total = float(np.sum(x))
    n = x.size
    if n == 0 or total <= 0.0:
        return 0.0
    idx = np.arange(1, n + 1, dtype=np.float64)
    return float(max(0.0, min(1.0, (2.0 * np.sum(idx * x) / (n * total)) - (n + 1.0) / n)))


def probe_mlx(
    model_path: str | Path,
    prompts: list[str] | None = None,
) -> ActivationForensics:
    """Optional MLX live forward-pass probe capturing hidden-state cosine velocity and outliers."""
    try:
        import mlx.core as mx
        import mlx_lm
    except ImportError as exc:
        raise RuntimeError(
            "MLX probe backend requires optional dependencies: install with `uv sync --extra mlx`."
        ) from exc

    model, tokenizer = mlx_lm.load(str(model_path))
    test_prompts = prompts or _default_prompts()
    layer_hidden: list[np.ndarray] = []
    outliers: dict[str, float] = {}

    text = test_prompts[0]
    tokens = mx.array([tokenizer.encode(text)])
    backbone = getattr(model, "model", model)
    embed = getattr(backbone, "embed_tokens", None)
    layers = getattr(backbone, "layers", None)
    if embed is None or layers is None:
        raise RuntimeError("Loaded MLX model does not expose embed_tokens/layers for hooking.")

    h = embed(tokens)
    mx.eval(h)
    layer_hidden.append(np.asarray(h[0, -1, :].astype(mx.float32)))

    for idx, layer in enumerate(layers):
        out = layer(h, mask=None, cache=None)
        h = out[0] if isinstance(out, tuple) else out
        mx.eval(h)
        arr = np.asarray(h[0].astype(mx.float32))
        rms = float(np.sqrt(np.mean(arr.astype(np.float64) ** 2)))
        outliers[f"layer_{idx}"] = round(float(np.max(np.abs(arr)) / max(rms, 1e-12)), 4)
        layer_hidden.append(arr[-1, :])

    return ActivationForensics(
        layer_cosine_velocity=_cosine_velocity(layer_hidden),
        activation_outliers=outliers,
        attention_heads=[],
        moe_routing=[],
        probe_backend="mlx",
        notes=[f"Captured {len(layers)} MLX layers on prompt length={int(tokens.shape[1])}."],
    )


def probe_torch(
    model_path: str | Path,
    prompts: list[str] | None = None,
    device: str = "cpu",
) -> ActivationForensics:
    """Optional PyTorch/transformers forward-pass probe for hidden states, attention, and routing."""
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch probe backend requires `torch` and `transformers` installed."
        ) from exc

    tokenizer = AutoTokenizer.from_pretrained(str(model_path))
    model = AutoModelForCausalLM.from_pretrained(
        str(model_path),
        torch_dtype=torch.bfloat16 if device != "cpu" else torch.float32,
    )
    model.to(device)
    model.eval()

    text = (prompts or _default_prompts())[0]
    inputs = tokenizer(text, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model(
            **inputs,
            output_hidden_states=True,
            output_attentions=True,
            use_cache=False,
        )

    hidden_states = outputs.hidden_states or []
    layer_vecs: list[np.ndarray] = []
    outliers: dict[str, float] = {}
    for idx, hs in enumerate(hidden_states):
        arr = hs[0].float().cpu().numpy()
        rms = float(np.sqrt(np.mean(arr.astype(np.float64) ** 2)))
        outliers[f"layer_{idx}"] = round(float(np.max(np.abs(arr)) / max(rms, 1e-12)), 4)
        layer_vecs.append(arr[-1, :])

    attn_profiles: list[AttentionHeadProfile] = []
    for l_idx, att in enumerate(outputs.attentions or []):
        attn_np = att[0].float().cpu().numpy()
        attn_profiles.extend(_profile_attention_matrix(attn_np, l_idx))

    moe_profiles: list[MoeRoutingProfile] = []
    router_logits = getattr(outputs, "router_logits", None)
    if router_logits:
        top_k = int(getattr(model.config, "num_experts_per_tok", 2))
        for l_idx, rlog in enumerate(router_logits):
            if rlog is None:
                continue
            r_np = rlog.float().cpu().numpy()
            if r_np.ndim == 3:
                r_np = r_np.reshape(-1, r_np.shape[-1])
            n_exp = r_np.shape[-1]
            shifted = r_np - np.max(r_np, axis=-1, keepdims=True)
            probs = np.exp(shifted) / np.sum(np.exp(shifted), axis=-1, keepdims=True)
            mean_probs = np.mean(probs, axis=0)
            ent = float(-np.sum(mean_probs * np.log(mean_probs + 1e-12)))
            topk_idx = np.argsort(r_np, axis=-1)[:, -min(top_k, n_exp) :]
            counts = np.bincount(topk_idx.reshape(-1), minlength=n_exp).astype(np.float64)
            cold_frac = float(np.mean(counts == 0.0))
            coact = 0.0
            if topk_idx.shape[0] > 1:
                sets = [set(row.tolist()) for row in topk_idx]
                overlaps = [
                    len(sets[i] & sets[i + 1]) / max(len(sets[i] | sets[i + 1]), 1)
                    for i in range(len(sets) - 1)
                ]
                coact = float(np.mean(overlaps))
            moe_profiles.append(
                MoeRoutingProfile(
                    layer_idx=l_idx,
                    num_experts=n_exp,
                    top_k=min(top_k, n_exp),
                    entropy=round(ent, 5),
                    gini=round(_gini(counts), 5),
                    cold_expert_frac=round(cold_frac, 5),
                    coactivation_score=round(coact, 5),
                )
            )

    return ActivationForensics(
        layer_cosine_velocity=_cosine_velocity(layer_vecs),
        activation_outliers=outliers,
        attention_heads=attn_profiles,
        moe_routing=moe_profiles,
        probe_backend="torch",
        notes=[f"Probed {len(layer_vecs) - 1} PyTorch layers on device={device}."],
    )


def probe_http_endpoint(
    base_url: str,
    model: str,
    prompts: list[str] | None = None,
    api_key: str | None = None,
    timeout_s: float = 120.0,
) -> ActivationForensics:
    """Probe an OpenAI-compatible HTTP endpoint for token logprob entropy and telemetry."""
    url = base_url.rstrip("/")
    if not url.endswith("/chat/completions"):
        if url.endswith("/v1"):
            url = f"{url}/chat/completions"
        else:
            url = f"{url}/v1/chat/completions"

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    test_prompts = prompts or _default_prompts()
    entropies: list[float] = []
    notes: list[str] = []

    with httpx.Client(timeout=timeout_s) as client:
        for idx, prompt in enumerate(test_prompts):
            payload: dict[str, Any] = {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.0,
                "logprobs": True,
                "top_logprobs": 5,
            }
            resp = client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
            usage = data.get("usage") or {}
            choices = data.get("choices") or []
            if choices:
                lp_content = (choices[0].get("logprobs") or {}).get("content") or []
                tok_ents: list[float] = []
                for item in lp_content:
                    top_lps = item.get("top_logprobs") or []
                    if not top_lps:
                        continue
                    lps = np.array([float(t.get("logprob", -20.0)) for t in top_lps], dtype=np.float64)
                    probs = np.exp(lps - np.max(lps))
                    probs = probs / np.sum(probs)
                    tok_ents.append(float(-np.sum(probs * np.log(probs + 1e-12))))
                if tok_ents:
                    mean_ent = float(np.mean(tok_ents))
                    entropies.append(round(mean_ent, 5))
                    notes.append(
                        f"prompt[{idx}]: tokens={len(tok_ents)}, mean_top5_entropy={mean_ent:.4f}"
                    )
            if usage:
                notes.append(
                    f"prompt[{idx}]: usage prompt={usage.get('prompt_tokens')}, "
                    f"completion={usage.get('completion_tokens')}"
                )

    outliers = {f"prompt_{i}_entropy": val for i, val in enumerate(entropies)}
    return ActivationForensics(
        layer_cosine_velocity=[],
        activation_outliers=outliers,
        attention_heads=[],
        moe_routing=[],
        probe_backend="http-openai",
        notes=notes or [f"Completed HTTP probe against {url} for model={model}."],
    )


__all__ = [
    "compute_sqnr_db_by_format",
    "probe_http_endpoint",
    "probe_mlx",
    "probe_safetensors_weights",
    "probe_torch",
]
