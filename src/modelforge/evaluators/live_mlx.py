# SPDX-License-Identifier: Apache-2.0
"""Real Apple Silicon MLX evaluator measuring exact logit KL, PPL, needle recall, and tok/s.

Executes real checkpoints via `mlx` and `mlx_lm` with hardware synchronization (`mx.eval`).
Fails loudly when `mlx`/`mlx_lm` is unavailable; never synthesizes mock or proxy numbers.
"""

from __future__ import annotations

import copy
import json
import math
import shutil
import time
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from modelforge.forges.signal_forge import extract_contrastive_directions
from modelforge.judges.gate import ZeroRegressionGate
from modelforge.schema import FullDossier, OptimizationTrial, ParetoFrontier

_DEFAULT_EVAL_TEXTS: tuple[str, ...] = (
    "Memory bandwidth bounds single-stream autoregressive decoding when batch size is one, "
    "because each generated token streams all active model weights from DRAM to compute units.",
    "Mixed-precision quantization preserves sensitive attention projections and boundary layers "
    "at higher bit widths while compressing redundant feed-forward experts to reduce memory traffic.",
    "To compute the determinant of a 2x2 matrix [[a, b], [c, d]], evaluate a*d - b*c. "
    "For [[7, 3], [2, 5]], the determinant is 35 - 6 = 29.",
)


def _require_mlx() -> tuple[Any, Any, Any]:
    try:
        import mlx.core as mx
        import mlx.nn as nn
        import mlx_lm
    except ImportError as exc:
        raise RuntimeError(
            "MLX live evaluation requires 'mlx' and 'mlx_lm'. "
            "Install with: uv sync --extra mlx (or run with an MLX-enabled Python environment)."
        ) from exc
    return mx, nn, mlx_lm


def _log_softmax_f32(logits: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    x_max = np.max(x, axis=-1, keepdims=True)
    shifted = x - x_max
    return shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))


def compute_exact_logit_kl_and_ppl(
    base_logits: np.ndarray,
    cand_logits: np.ndarray,
    target_ids: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute exact full-vocabulary forward KL ``D_KL(P_base || P_cand)``, PPL, and top-1 match.

    Parameters
    ----------
    base_logits, cand_logits:
        Arrays of shape ``[T, V]`` (or ``[B, T, V]``) containing raw next-token logits.
    target_ids:
        Optional shifted ground-truth token IDs matching the leading dimensions of logits.
    """
    b = np.asarray(base_logits, dtype=np.float64).reshape(-1, base_logits.shape[-1])
    c = np.asarray(cand_logits, dtype=np.float64).reshape(-1, cand_logits.shape[-1])
    if b.shape != c.shape:
        raise ValueError(f"Logit shape mismatch: base={b.shape}, cand={c.shape}")
    if b.shape[0] == 0:
        raise ValueError("Empty logit sequence passed to compute_exact_logit_kl_and_ppl.")

    log_p = _log_softmax_f32(b)
    log_q = _log_softmax_f32(c)
    p = np.exp(log_p)
    kl_per_tok = np.sum(p * (log_p - log_q), axis=-1)
    mean_kl = float(max(0.0, np.mean(kl_per_tok)))
    max_kl = float(max(0.0, np.max(kl_per_tok)))
    top1_agree = float(np.mean(np.argmax(b, axis=-1) == np.argmax(c, axis=-1)))

    res: dict[str, float] = {
        "kl_delta": round(mean_kl, 6),
        "max_token_kl": round(max_kl, 6),
        "top1_agreement": round(top1_agree, 4),
        "evaluated_tokens": float(b.shape[0]),
    }
    if target_ids is not None:
        tgt = np.asarray(target_ids, dtype=np.int64).reshape(-1)
        if tgt.size != b.shape[0]:
            raise ValueError(f"target_ids size {tgt.size} != logits tokens {b.shape[0]}")
        rows = np.arange(tgt.size)
        base_nll = float(-np.mean(log_p[rows, tgt]))
        cand_nll = float(-np.mean(log_q[rows, tgt]))
        base_ppl = float(math.exp(min(base_nll, 80.0)))
        cand_ppl = float(math.exp(min(cand_nll, 80.0)))
        res["base_perplexity"] = round(base_ppl, 4)
        res["perplexity"] = round(cand_ppl, 4)
        res["perplexity_ratio"] = round(cand_ppl / max(base_ppl, 1e-12), 6)
        res["ppl_delta"] = round(cand_ppl - base_ppl, 4)
    return res


def _model_param_bytes(model: Any, mx: Any) -> int:
    from mlx.utils import tree_flatten

    total = 0
    for _, arr in tree_flatten(model.parameters()):
        if isinstance(arr, mx.array):
            total += int(arr.nbytes)
    return total


def _forward_logits_and_targets(model: Any, tokenizer: Any, texts: Sequence[str], mx: Any) -> tuple[np.ndarray, np.ndarray]:
    logits_all: list[np.ndarray] = []
    targets_all: list[np.ndarray] = []
    for text in texts:
        ids = tokenizer.encode(text)
        if len(ids) < 4:
            continue
        x = mx.array([ids[:-1]], dtype=mx.int32)
        out = model(x)
        mx.eval(out)
        arr = np.asarray(out[0].astype(mx.float32))
        logits_all.append(arr)
        targets_all.append(np.asarray(ids[1:], dtype=np.int64))
    if not logits_all:
        raise ValueError("No evaluation text produced >= 4 tokens.")
    return np.concatenate(logits_all, axis=0), np.concatenate(targets_all, axis=0)


def _quantize_global_kv_layers(
    cache: list[Any],
    kv_group_size: int,
    kv_bits: int,
) -> tuple[int, int]:
    """Quantize unbounded ``KVCache`` layers while keeping bounded ``RotatingKVCache`` in BF16.

    On hybrid sliding-window + global architectures, ``mlx_lm`` does not support quantized
    ``RotatingKVCache`` rings; quantizing only the unbounded ``KVCache`` layers targets the
    layers whose memory actually grows with context length.
    """
    quantized_layers = 0
    bf16_rotating_layers = 0
    for idx, entry in enumerate(cache):
        cls_name = type(entry).__name__
        if cls_name == "QuantizedKVCache":
            quantized_layers += 1
        elif cls_name == "RotatingKVCache":
            bf16_rotating_layers += 1
        elif cls_name == "KVCache" and hasattr(entry, "to_quantized"):
            cache[idx] = entry.to_quantized(group_size=kv_group_size, bits=kv_bits)
            quantized_layers += 1
    return quantized_layers, bf16_rotating_layers


def _timed_greedy_decode(
    model: Any,
    tokenizer: Any,
    prompt: str,
    n_steps: int,
    mx: Any,
    *,
    kv_bits: int | None = None,
    kv_group_size: int = 64,
) -> tuple[float, list[int]]:
    """Run hardware-synchronized greedy decode and return ``(tok_s, token_ids)``."""
    from mlx_lm.models.cache import make_prompt_cache

    ids = tokenizer.encode(prompt)
    cache = make_prompt_cache(model)
    x = mx.array([ids], dtype=mx.int32)
    logits = model(x, cache=cache)
    if kv_bits is not None:
        _quantize_global_kv_layers(cache, kv_group_size, kv_bits)
    mx.eval(logits)
    nxt = int(mx.argmax(logits[0, -1, :]).item())
    gen_ids = [nxt]

    t0 = time.perf_counter()
    for _ in range(max(1, n_steps - 1)):
        x_step = mx.array([[nxt]], dtype=mx.int32)
        logits = model(x_step, cache=cache)
        if kv_bits is not None:
            _quantize_global_kv_layers(cache, kv_group_size, kv_bits)
        mx.eval(logits)
        nxt = int(mx.argmax(logits[0, -1, :]).item())
        gen_ids.append(nxt)
    elapsed = max(time.perf_counter() - t0, 1e-6)
    return float((len(gen_ids) - 1) / elapsed), gen_ids


def _bits_for_module_path(path: str, module: Any, sensitivity_mode: str, num_layers: int) -> tuple[int, int] | None:
    """Choose ``(bits, group_size)`` for a linear module under uniform or mixed-precision mode."""
    low = path.lower()
    if any(skip in low for skip in ("lm_head", "embed_tokens", "norm", "router", "gate_proj_router", "vision_tower")):
        return None
    if hasattr(module, "weight") and hasattr(module.weight, "shape"):
        in_dim = int(module.weight.shape[-1])
        if in_dim % 64 != 0:
            return None
    if sensitivity_mode == "uniform_3bit":
        return (3, 64)
    if sensitivity_mode == "uniform_4bit":
        return (4, 64)
    if sensitivity_mode == "uniform_6bit":
        return (6, 64)
    if sensitivity_mode == "uniform_8bit":
        return (8, 64)

    # Sensitivity-weighted mixed precision: protect boundary layers, attention/MLA/GDN, and shared experts.
    layer_idx: int | None = None
    parts = path.split(".")
    for i, part in enumerate(parts[:-1]):
        if part == "layers" and parts[i + 1].isdigit():
            layer_idx = int(parts[i + 1])
            break
    is_boundary = layer_idx is not None and (layer_idx <= 1 or layer_idx >= max(0, num_layers - 2))
    is_attn_like = any(k in low for k in ("self_attn", "q_proj", "k_proj", "v_proj", "o_proj", "linear_attn", "gdn", "mla", "kv_"))
    is_shared = "shared_expert" in low
    if sensitivity_mode == "mixed_3_4":
        if is_boundary or is_attn_like or is_shared:
            return (4, 64)
        if "mlp" in low or "switch_mlp" in low or "experts" in low:
            return (3, 64)
        return (4, 64)
    if is_boundary or is_attn_like or is_shared:
        return (8, 64)
    if "mlp" in low or "switch_mlp" in low or "experts" in low:
        return (4, 64)
    return (6, 64)


def _requantize_model_in_place(model: Any, scheme: str, num_layers: int, mx: Any, nn: Any) -> int:
    """Quantize/requantize linear and quantized-linear layers in-place using real MLX kernels.

    Never fakes higher precision by up-quantizing an already-quantized weight to more bits.
    """
    changed = 0

    def _visit(parent: Any, prefix: str) -> None:
        nonlocal changed
        children = parent.children() if hasattr(parent, "children") else {}
        for name, child in list(children.items()):
            full_path = f"{prefix}.{name}" if prefix else name
            if isinstance(child, list):
                for idx, elem in enumerate(child):
                    _visit(elem, f"{full_path}.{idx}")
                continue
            target = _bits_for_module_path(full_path, child, scheme, num_layers)
            if isinstance(child, nn.QuantizedLinear) and target is not None:
                bits, gs = target
                cur_bits = int(getattr(child, "bits", 0))
                cur_gs = int(getattr(child, "group_size", 64))
                # Do not silently up-quantize low-bit weights to higher bit width.
                if bits < cur_bits or (bits == cur_bits and gs != cur_gs):
                    dense_w = mx.dequantize(
                        child.weight,
                        child.scales,
                        child.biases,
                        group_size=cur_gs,
                        bits=cur_bits,
                    )
                    q_w, scales, biases = mx.quantize(dense_w, group_size=gs, bits=bits)
                    child.weight = q_w
                    child.scales = scales
                    child.biases = biases
                    child.bits = bits
                    child.group_size = gs
                    mx.eval(child.weight, child.scales, child.biases)
                    changed += 1
            elif isinstance(child, nn.Linear) and target is not None:
                bits, gs = target
                q_mod = nn.QuantizedLinear.from_linear(child, group_size=gs, bits=bits)
                mx.eval(q_mod.weight, q_mod.scales, q_mod.biases)
                setattr(parent, name, q_mod)
                changed += 1
            elif hasattr(child, "children"):
                _visit(child, full_path)

    _visit(model, "")
    return changed


def evaluate_mlx_quant_plan(
    model_path: str | Path,
    *,
    schemes: Sequence[str] | None = None,
    eval_texts: Sequence[str] = _DEFAULT_EVAL_TEXTS,
    decode_steps: int = 32,
    export_dir: str | Path | None = None,
    export_scheme: str | None = None,
) -> dict[str, Any]:
    """Evaluate baseline vs real MLX uniform and sensitivity-weighted mixed quantization."""
    mx, nn, mlx_lm = _require_mlx()
    mpath = Path(model_path)
    if not mpath.exists():
        raise FileNotFoundError(f"Model path not found: {mpath}")

    cfg = json.loads((mpath / "config.json").read_text(encoding="utf-8"))
    text_cfg = cfg.get("text_config", cfg)
    num_layers = int(text_cfg.get("num_hidden_layers", 1))
    quant_cfg = cfg.get("quantization") or cfg.get("quantization_config") or {}
    base_bits = quant_cfg.get("bits") if isinstance(quant_cfg, dict) else None
    if schemes is None:
        schemes = ("uniform_3bit", "mixed_3_4") if base_bits == 4 else ("uniform_4bit", "mixed_4_6_8")
    else:
        schemes = tuple(schemes)

    base_model, tokenizer = mlx_lm.load(str(mpath))
    base_bytes = _model_param_bytes(base_model, mx)
    base_logits, targets = _forward_logits_and_targets(base_model, tokenizer, eval_texts, mx)
    base_tok_s, _ = _timed_greedy_decode(
        base_model, tokenizer, eval_texts[0], decode_steps, mx
    )
    del base_model
    mx.clear_cache()

    results: list[dict[str, Any]] = []
    for scheme in schemes:
        cand_model, _ = mlx_lm.load(str(mpath))
        changed = _requantize_model_in_place(cand_model, scheme, num_layers, mx, nn)
        cand_bytes = _model_param_bytes(cand_model, mx)
        cand_logits, _ = _forward_logits_and_targets(cand_model, tokenizer, eval_texts, mx)
        cand_tok_s, _ = _timed_greedy_decode(
            cand_model, tokenizer, eval_texts[0], decode_steps, mx
        )
        kl_stats = compute_exact_logit_kl_and_ppl(base_logits, cand_logits, targets)
        row = {
            "scheme": scheme,
            "verification_mode": "live_measured",
            "layers_modified": changed,
            "base_memory_gb": round(base_bytes / (1024**3), 4),
            "memory_gb": round(cand_bytes / (1024**3), 4),
            "compression_ratio": round(base_bytes / max(1, cand_bytes), 4),
            "base_decode_tok_s": round(base_tok_s, 2),
            "decode_tok_s": round(cand_tok_s, 2),
            "speedup_x": round(cand_tok_s / max(base_tok_s, 1e-6), 4),
            **kl_stats,
        }
        results.append(row)

        if export_dir is not None and (export_scheme is None or export_scheme == scheme):
            if export_scheme == scheme or (export_scheme is None and scheme == schemes[-1]):
                out_p = Path(export_dir)
                out_p.mkdir(parents=True, exist_ok=True)
                from mlx_lm.utils import save_config, save_model

                save_model(out_p, cand_model)
                new_cfg = copy.deepcopy(cfg)
                new_cfg["modelforge_quant_scheme"] = scheme
                save_config(new_cfg, out_p / "config.json")
                for tok_file in mpath.iterdir():
                    if tok_file.is_file() and (
                        "token" in tok_file.name.lower()
                        or tok_file.name.endswith(".jinja")
                        or tok_file.name in ("merges.txt", "vocab.json")
                    ):
                        shutil.copy2(tok_file, out_p / tok_file.name)
                row["exported_to"] = str(out_p)
        del cand_model
        mx.clear_cache()

    return {
        "model_path": str(mpath),
        "verification_mode": "live_measured",
        "baseline": {
            "memory_gb": round(base_bytes / (1024**3), 4),
            "decode_tok_s": round(base_tok_s, 2),
        },
        "trials": results,
    }


def evaluate_mlx_kv_plan(
    model_path: str | Path,
    *,
    kv_configs: Sequence[tuple[int | None, int]] = ((8, 64), (4, 64)),
    eval_texts: Sequence[str] = _DEFAULT_EVAL_TEXTS,
    needle_ctx: int = 2048,
    decode_steps: int = 32,
) -> dict[str, Any]:
    """Evaluate real BF16 KV cache vs quantized KV cache (KL, PPL, needle recall, tok/s)."""
    mx, _nn, mlx_lm = _require_mlx()
    from mlx_lm.models.cache import make_prompt_cache

    mpath = Path(model_path)
    model, tokenizer = mlx_lm.load(str(mpath))

    def _run_prefill_kv_logits(kv_bits: int | None, kv_gs: int) -> tuple[np.ndarray, np.ndarray, int, int]:
        logits_all: list[np.ndarray] = []
        tgts_all: list[np.ndarray] = []
        q_layers = 0
        bf16_rot_layers = 0
        for text in eval_texts:
            ids = tokenizer.encode(text)
            if len(ids) < 8:
                continue
            split = len(ids) // 2
            cache = make_prompt_cache(model)
            # Prefill first half, quantize global KV cache, then teacher-force second half reading compressed KV.
            p_logits = model(mx.array([ids[:split]], dtype=mx.int32), cache=cache)
            mx.eval(p_logits)
            if kv_bits is not None:
                q_layers, bf16_rot_layers = _quantize_global_kv_layers(cache, kv_gs, kv_bits)
            else:
                bf16_rot_layers = sum(1 for c in cache if type(c).__name__ == "RotatingKVCache")
            step_logits = []
            for tok in ids[split:-1]:
                lg = model(mx.array([[tok]], dtype=mx.int32), cache=cache)
                if kv_bits is not None:
                    _quantize_global_kv_layers(cache, kv_gs, kv_bits)
                mx.eval(lg)
                step_logits.append(np.asarray(lg[0, -1, :].astype(mx.float32)))
            logits_all.append(np.stack(step_logits, axis=0))
            tgts_all.append(np.asarray(ids[split + 1 :], dtype=np.int64))
        return np.concatenate(logits_all, axis=0), np.concatenate(tgts_all, axis=0), q_layers, bf16_rot_layers

    def _run_needle(kv_bits: int | None, kv_gs: int) -> bool:
        nonce = f"MFK-{uuid.uuid4().hex[:8].upper()}"
        filler = (
            "Cache residency, quantization scale overhead, and unified memory bandwidth "
            "determine practical token generation throughput.\n"
        )
        n_rep = max(4, needle_ctx // 20)
        lines = [f"[row {i}] {filler}" for i in range(n_rep)]
        lines.insert(n_rep // 2, f"CRITICAL TOKEN: {nonce}\n")
        prompt = "".join(lines) + "\nReply ONLY with the exact CRITICAL TOKEN value:"
        _, gen_ids = _timed_greedy_decode(model, tokenizer, prompt, 24, mx, kv_bits=kv_bits, kv_group_size=kv_gs)
        text = tokenizer.decode(gen_ids)
        return nonce in text

    base_logits, targets, _, base_rot_layers = _run_prefill_kv_logits(None, 64)
    base_tok_s, _ = _timed_greedy_decode(model, tokenizer, eval_texts[0], decode_steps, mx, kv_bits=None)
    base_needle = _run_needle(None, 64)

    trials: list[dict[str, Any]] = []
    for kv_bits, kv_gs in kv_configs:
        cand_logits, _, q_layers, bf16_rot_layers = _run_prefill_kv_logits(kv_bits, kv_gs)
        cand_tok_s, _ = _timed_greedy_decode(
            model, tokenizer, eval_texts[0], decode_steps, mx, kv_bits=kv_bits, kv_group_size=kv_gs
        )
        hit = _run_needle(kv_bits, kv_gs)
        kl_stats = compute_exact_logit_kl_and_ppl(base_logits, cand_logits, targets)
        trials.append(
            {
                "kv_bits": kv_bits if kv_bits is not None else 16,
                "kv_group_size": kv_gs,
                "quantized_kv_layers": q_layers,
                "bf16_rotating_layers": bf16_rot_layers,
                "verification_mode": "live_measured",
                "needle_recall": 1.0 if hit else 0.0,
                "base_decode_tok_s": round(base_tok_s, 2),
                "decode_tok_s": round(cand_tok_s, 2),
                "speedup_x": round(cand_tok_s / max(base_tok_s, 1e-6), 4),
                **kl_stats,
            }
        )
    model = None
    mx.clear_cache()
    return {
        "model_path": str(mpath),
        "verification_mode": "live_measured",
        "baseline": {
            "kv_bits": 16,
            "bf16_rotating_layers": base_rot_layers,
            "decode_tok_s": round(base_tok_s, 2),
            "needle_recall": 1.0 if base_needle else 0.0,
        },
        "trials": trials,
    }


def extract_mlx_layer_metrics_and_steering(
    model_path: str | Path,
    pos_prompts: Sequence[str],
    neg_prompts: Sequence[str],
    *,
    num_components: int = 4,
    export_npz: str | Path | None = None,
) -> dict[str, Any]:
    """Collect real per-layer residual activations, cosine velocities, and Gram-Schmidt vectors."""
    mx, _nn, mlx_lm = _require_mlx()
    mpath = Path(model_path)
    model, tokenizer = mlx_lm.load(str(mpath))

    inner = getattr(model, "language_model", model)
    backbone = getattr(inner, "model", inner)
    layers = getattr(backbone, "layers", None)
    if layers is None:
        raise RuntimeError(f"Unsupported MLX model layout for hidden-state extraction: {type(model).__name__}")

    def _capture(prompts: Sequence[str]) -> np.ndarray:
        from mlx_lm.models.base import create_attention_mask

        per_prompt: list[np.ndarray] = []
        for prompt in prompts:
            ids = tokenizer.encode(prompt)
            h = backbone.embed_tokens(mx.array([ids], dtype=mx.int32))
            if hasattr(backbone, "_masks"):
                masks = backbone._masks(h, [None] * len(layers))
            else:
                shared_mask = create_attention_mask(h, None)
                masks = [shared_mask] * len(layers)
            layer_vecs: list[np.ndarray] = []
            for layer, layer_mask in zip(layers, masks, strict=False):
                try:
                    out = layer(h, mask=layer_mask, cache=None)
                except TypeError:
                    out = layer(h, layer_mask)
                h = out[0] if isinstance(out, tuple) else out
                mx.eval(h)
                # Last-token residual vector [D]
                layer_vecs.append(np.asarray(h[0, -1, :].astype(mx.float32)))
            per_prompt.append(np.stack(layer_vecs, axis=0))  # [L, D]
        return np.transpose(np.stack(per_prompt, axis=0), (1, 0, 2))  # [L, N, D]

    pos_acts = _capture(pos_prompts)
    neg_acts = _capture(neg_prompts)
    directions = extract_contrastive_directions(pos_acts, neg_acts, num_components=num_components)

    # Real per-layer cosine velocity across combined prompts.
    all_acts = np.concatenate([pos_acts, neg_acts], axis=1)  # [L, 2N, D]
    velocities: list[float] = []
    for li in range(all_acts.shape[0] - 1):
        a = all_acts[li]
        b = all_acts[li + 1]
        num = np.sum(a * b, axis=-1)
        den = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + 1e-12
        cos_sim = np.clip(num / den, -1.0, 1.0)
        velocities.append(round(float(np.mean(1.0 - cos_sim)), 5))

    out_info: dict[str, Any] = {
        "model_path": str(mpath),
        "verification_mode": "live_measured",
        "num_layers": int(pos_acts.shape[0]),
        "hidden_dim": int(pos_acts.shape[2]),
        "layer_cosine_velocities": velocities,
        "separation_scores": [round(float(v), 4) for v in directions.separation_scores],
        "orthogonality_max_dot": round(float(directions.orthogonality_max_dot), 8),
    }
    if export_npz is not None:
        out_p = Path(export_npz)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            str(out_p),
            primary_vectors=directions.primary_vectors,
            principal_components=directions.principal_components,
            explained_variance_ratio=directions.explained_variance_ratio,
            separation_scores=directions.separation_scores,
            layer_cosine_velocities=np.asarray(velocities, dtype=np.float32),
        )
        out_info["exported_npz"] = str(out_p)
    model = None
    mx.clear_cache()
    return out_info


def live_mlx_results_to_trials(kind: str, payload: dict[str, Any]) -> list[OptimizationTrial]:
    """Convert live MLX evaluation JSON payloads into verified OptimizationTrial records."""
    gate = ZeroRegressionGate()
    trials: list[OptimizationTrial] = []
    if kind == "quant":
        for row in payload.get("trials", []):
            scheme = str(row["scheme"])
            metrics = {
                k: float(row[k])
                for k in (
                    "kl_delta",
                    "max_token_kl",
                    "perplexity",
                    "base_perplexity",
                    "perplexity_ratio",
                    "ppl_delta",
                    "top1_agreement",
                    "memory_gb",
                    "base_memory_gb",
                    "compression_ratio",
                    "decode_tok_s",
                    "base_decode_tok_s",
                    "speedup_x",
                    "layers_modified",
                    "evaluated_tokens",
                )
                if k in row and row[k] is not None
            }
            accepted, reasons = gate.evaluate(metrics)
            reason_txt = (
                "live_mlx_verified: passed zero-regression KL/PPL gates"
                if accepted
                else "; ".join(reasons)
            )
            trials.append(
                OptimizationTrial(
                    pillar="quant",
                    trial_id=f"live_mlx_{scheme}",
                    config={
                        "backend": "mlx",
                        "scheme": scheme,
                        "model_path": payload.get("model_path"),
                        "exported_to": row.get("exported_to"),
                    },
                    accepted=accepted,
                    verification_mode="live_measured",
                    metrics=metrics,
                    reason=reason_txt,
                )
            )
    elif kind == "kv":
        for row in payload.get("trials", []):
            bits = int(row["kv_bits"])
            gs = int(row.get("kv_group_size", 64))
            metrics = {
                k: float(row[k])
                for k in (
                    "kl_delta",
                    "max_token_kl",
                    "perplexity",
                    "base_perplexity",
                    "perplexity_ratio",
                    "ppl_delta",
                    "top1_agreement",
                    "needle_recall",
                    "quantized_kv_layers",
                    "bf16_rotating_layers",
                    "decode_tok_s",
                    "base_decode_tok_s",
                    "speedup_x",
                    "evaluated_tokens",
                )
                if k in row and row[k] is not None
            }
            accepted, reasons = gate.evaluate(metrics)
            reason_txt = (
                "live_mlx_verified: passed zero-regression KL/PPL/needle gates"
                if accepted
                else "; ".join(reasons)
            )
            trials.append(
                OptimizationTrial(
                    pillar="kv",
                    trial_id=f"live_mlx_kv_{bits}bit_g{gs}",
                    config={
                        "backend": "mlx",
                        "kv_bits": bits,
                        "kv_group_size": gs,
                        "model_path": payload.get("model_path"),
                    },
                    accepted=accepted,
                    verification_mode="live_measured",
                    metrics=metrics,
                    reason=reason_txt,
                )
            )
    elif kind == "signal":
        seps = [float(x) for x in payload.get("separation_scores", [])]
        ortho = float(payload.get("orthogonality_max_dot", 0.0))
        metrics = {
            "num_layers": float(payload.get("num_layers", 0)),
            "hidden_dim": float(payload.get("hidden_dim", 0)),
            "max_separation_score": max(seps) if seps else 0.0,
            "mean_separation_score": (sum(seps) / len(seps)) if seps else 0.0,
            "orthogonality_max_dot": ortho,
        }
        accepted = ortho <= 1e-4 and (max(seps) if seps else 0.0) > 0.0
        reason_txt = (
            "live_mlx_verified: extracted real masked hidden states and orthogonal steering vectors"
            if accepted
            else f"steering extraction failed orthogonality/separation check (ortho={ortho:.3e})"
        )
        trials.append(
            OptimizationTrial(
                pillar="signal",
                trial_id="live_mlx_gram_schmidt_steering",
                config={
                    "backend": "mlx",
                    "model_path": payload.get("model_path"),
                    "exported_npz": payload.get("exported_npz"),
                },
                accepted=accepted,
                verification_mode="live_measured",
                metrics=metrics,
                reason=reason_txt,
            )
        )
    else:
        raise ValueError(f"Unsupported live MLX trial kind: {kind!r}")
    return trials


def merge_live_mlx_into_dossier(
    dossier_path: str | Path,
    kind: str,
    payload: dict[str, Any],
) -> list[OptimizationTrial]:
    """Merge real live_measured MLX trials idempotently into an existing dossier.json."""
    dp = Path(dossier_path)
    dossier = FullDossier.model_validate_json(dp.read_text(encoding="utf-8"))
    new_trials = live_mlx_results_to_trials(kind, payload)
    new_ids = {(t.pillar, t.trial_id) for t in new_trials}

    frontier = dossier.frontiers.get(kind)
    if frontier is None:
        frontier = ParetoFrontier(pillar=kind)
        dossier.frontiers[kind] = frontier
    frontier.trials = [t for t in frontier.trials if (t.pillar, t.trial_id) not in new_ids] + new_trials

    accepted_live = [t for t in new_trials if t.accepted]
    if accepted_live:
        best = min(accepted_live, key=lambda t: t.metrics.get("kl_delta", 0.0))
        frontier.winning_config = dict(best.config)
        frontier.winning_summary = f"live_mlx selected {best.trial_id}: {best.reason}"

    dossier.rejected_ledger = [
        t for t in dossier.rejected_ledger if (t.pillar, t.trial_id) not in new_ids
    ] + [t for t in new_trials if not t.accepted]

    dp.write_text(
        json.dumps(dossier.model_dump(mode="json"), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return new_trials
