# SPDX-License-Identifier: Apache-2.0
"""QuantForge: sensitivity-weighted MCKP mixed-precision, rotation, and Engram optimizer."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from modelforge.judges.gate import GateThresholds, ZeroRegressionGate
from modelforge.judges.ledger import ParetoLedger, non_dominated_frontier, select_winner
from modelforge.schema import (
    HardwareSpec,
    ModelAnatomyReport,
    OptimizationTrial,
    ParetoFrontier,
    TensorForensic,
)

ALLOWED_AGY_MODELS: tuple[str, ...] = ("gemini-4-neon-xhigh", "gemini-helium-xhigh")

# Exact storage cost (effective bits per weight including block scales/zeros) and baseline SQNR.
QUANT_FORMAT_SPECS: dict[str, dict[str, float]] = {
    "BF16": {"bpw": 16.0, "base_sqnr_db": 96.0, "requires_fp8": 0.0, "requires_fp4": 0.0, "rot_gain_max": 0.0},
    "FP8_E4M3": {"bpw": 8.25, "base_sqnr_db": 40.0, "requires_fp8": 1.0, "requires_fp4": 0.0, "rot_gain_max": 1.8},
    "MXFP4": {"bpw": 4.25, "base_sqnr_db": 20.5, "requires_fp8": 0.0, "requires_fp4": 1.0, "rot_gain_max": 3.8},
    "NVFP4": {"bpw": 4.50, "base_sqnr_db": 22.8, "requires_fp8": 0.0, "requires_fp4": 1.0, "rot_gain_max": 4.1},
    "INT4_G64": {"bpw": 4.28, "base_sqnr_db": 22.2, "requires_fp8": 0.0, "requires_fp4": 0.0, "rot_gain_max": 4.6},
    "INT4_G32": {"bpw": 4.53, "base_sqnr_db": 23.6, "requires_fp8": 0.0, "requires_fp4": 0.0, "rot_gain_max": 4.2},
    "INT3_G32": {"bpw": 3.53, "base_sqnr_db": 17.5, "requires_fp8": 0.0, "requires_fp4": 0.0, "rot_gain_max": 5.2},
    "INT2_G32": {"bpw": 2.53, "base_sqnr_db": 11.4, "requires_fp8": 0.0, "requires_fp4": 0.0, "rot_gain_max": 6.0},
}

ENGRAM_FORMAT_SPECS: dict[str, dict[str, float]] = {
    "MXFP8": {"bpw": 8.25, "base_sqnr_db": 40.5},
    "FP8_E4M3": {"bpw": 8.25, "base_sqnr_db": 40.0},
    "INT4_G64": {"bpw": 4.28, "base_sqnr_db": 22.0},
    "INT4_G32": {"bpw": 4.53, "base_sqnr_db": 23.4},
    "INT2_G32": {"bpw": 2.53, "base_sqnr_db": 11.0},
}

DEFAULT_WEIGHT_FORMATS: tuple[str, ...] = (
    "BF16",
    "FP8_E4M3",
    "NVFP4",
    "MXFP4",
    "INT4_G32",
    "INT4_G64",
    "INT3_G32",
    "INT2_G32",
)


@dataclass(frozen=True)
class QuantOption:
    """Single candidate quantization choice for one tensor or layer group."""

    fmt: str
    hadamard: bool
    bpw: float
    byte_cost: int
    sqnr_db: float
    utility: float
    is_engram: bool = False


@dataclass(frozen=True)
class QuantItem:
    """Decision item fed into the MCKP solver."""

    name: str
    layer_idx: int | None
    role: str
    num_params: int
    orig_bytes: int
    sensitivity: float
    is_engram: bool
    options: tuple[QuantOption, ...]


def _dtype_bytes(dtype: str) -> float:
    upper = dtype.upper()
    if any(tag in upper for tag in ("F32", "FP32", "I32")):
        return 4.0
    if any(tag in upper for tag in ("BF16", "F16", "FP16", "I16")):
        return 2.0
    if any(tag in upper for tag in ("F8", "FP8", "U8", "I8", "MXFP8")):
        return 1.0
    return 2.0


def _sensitivity_weight(role: str, layer_idx: int | None, num_layers: int) -> float:
    """Assign sensitivity weight reflecting downstream KL amplification."""
    lower = role.lower()
    if any(k in lower for k in ("embed", "lm_head", "head", "router", "gate_proj_router", "norm")):
        base = 2.6
    elif any(k in lower for k in ("engram", "ngram")):
        base = 0.45
    elif any(k in lower for k in ("mla", "kv_a", "kv_b", "gdn", "recurrent", "ssm", "q_proj", "k_proj", "v_proj", "o_proj", "attn")):
        base = 1.65
    elif any(k in lower for k in ("shared_expert", "dense_mlp", "dense")):
        base = 1.25
    elif "moe" in lower or "expert" in lower:
        base = 0.85
    else:
        base = 1.0

    # Protect input/output boundary layers more heavily against compounding error.
    if layer_idx is not None and num_layers > 2:
        if layer_idx == 0 or layer_idx == num_layers - 1:
            base *= 1.35
        elif layer_idx == 1 or layer_idx == num_layers - 2:
            base *= 1.15
    return base


def _estimate_sqnr_db(
    fmt: str,
    *,
    kurtosis: float,
    outlier_ratio: float,
    hadamard: bool,
    measured_sqnr: float | None = None,
    is_engram: bool = False,
) -> float:
    if fmt == "BF16" and measured_sqnr is None:
        return 96.0
    spec = ENGRAM_FORMAT_SPECS[fmt] if is_engram else QUANT_FORMAT_SPECS[fmt]
    if measured_sqnr is not None and math.isfinite(measured_sqnr):
        base = float(measured_sqnr)
    else:
        # Gaussian reference minus outlier-kurtosis distortion penalty.
        excess_kurtosis = max(0.0, kurtosis - 3.0)
        outlier_penalty = 2.4 * math.log1p(max(0.0, outlier_ratio - 3.5)) + 0.35 * math.log1p(excess_kurtosis)
        base = spec["base_sqnr_db"] - (0.35 * outlier_penalty if spec["bpw"] >= 8.0 else outlier_penalty)

    if hadamard and fmt != "BF16":
        max_gain = 1.2 if is_engram else QUANT_FORMAT_SPECS[fmt]["rot_gain_max"]
        excess = max(0.0, outlier_ratio - 3.8) + 0.25 * max(0.0, kurtosis - 3.5)
        gain = max_gain * (1.0 - math.exp(-excess / 4.0))
        return round(min(96.0, base + gain), 4)
    return round(base, 4)


def _available_formats(
    requested: Sequence[str] | None,
    hardware: HardwareSpec | None,
    *,
    include_software_fp4: bool = True,
) -> list[str]:
    candidates = list(requested) if requested is not None else list(DEFAULT_WEIGHT_FORMATS)
    filtered: list[str] = []
    for fmt in candidates:
        if fmt not in QUANT_FORMAT_SPECS:
            raise ValueError(f"Unknown quantization format '{fmt}'. Valid: {sorted(QUANT_FORMAT_SPECS)}")
        if hardware is not None and not include_software_fp4:
            spec = QUANT_FORMAT_SPECS[fmt]
            if spec["requires_fp4"] and not hardware.supports_fp4:
                continue
            if spec["requires_fp8"] and not hardware.supports_fp8:
                continue
        filtered.append(fmt)
    if "BF16" not in filtered:
        filtered.insert(0, "BF16")
    return filtered


def _build_items_from_forensics(
    anatomy: ModelAnatomyReport,
    formats: Sequence[str],
    *,
    outlier_rot_threshold: float = 5.5,
    engram_formats: Sequence[str] = ("MXFP8", "INT4_G64", "INT4_G32", "INT2_G32"),
) -> list[QuantItem]:
    num_layers = max(1, len(anatomy.layers))
    items: list[QuantItem] = []

    forensics: list[TensorForensic] = list(anatomy.tensor_forensics)
    if forensics:
        seen_engram_bytes = 0
        for tf in forensics:
            num_params = int(np.prod(tf.shape)) if tf.shape else max(1, int(tf.num_bytes / _dtype_bytes(tf.dtype)))
            is_engram = "engram" in tf.role.lower() or "engram" in tf.name.lower() or "ngram" in tf.name.lower()
            if is_engram:
                seen_engram_bytes += tf.num_bytes
            sens = _sensitivity_weight(tf.role, tf.layer_idx, num_layers)
            opts: list[QuantOption] = []
            fmt_list = engram_formats if is_engram else formats
            for fmt in fmt_list:
                bpw = ENGRAM_FORMAT_SPECS[fmt]["bpw"] if is_engram else QUANT_FORMAT_SPECS[fmt]["bpw"]
                byte_cost = max(1, int(round(num_params * bpw / 8.0)))
                measured = tf.sqnr_db_by_format.get(fmt)
                rot_variants = [False]
                if (
                    not is_engram
                    and fmt != "BF16"
                    and (tf.outlier_ratio >= outlier_rot_threshold or tf.kurtosis >= 6.0)
                ):
                    rot_variants.append(True)
                for hadamard in rot_variants:
                    sqnr = _estimate_sqnr_db(
                        fmt,
                        kurtosis=tf.kurtosis,
                        outlier_ratio=tf.outlier_ratio,
                        hadamard=hadamard,
                        measured_sqnr=measured,
                        is_engram=is_engram,
                    )
                    # Mild runtime penalty for rotation keeps Hadamard strictly purposeful.
                    rot_cost = 0.25 if hadamard else 0.0
                    # Concave utility in SQNR weighted by tensor share and sensitivity.
                    size_weight = math.log1p(num_params / 1e6) + 0.5
                    utility = sens * size_weight * (min(sqnr, 60.0) - rot_cost)
                    opts.append(
                        QuantOption(
                            fmt=fmt,
                            hadamard=hadamard,
                            bpw=bpw,
                            byte_cost=byte_cost,
                            sqnr_db=sqnr,
                            utility=utility,
                            is_engram=is_engram,
                        )
                    )
            items.append(
                QuantItem(
                    name=tf.name,
                    layer_idx=tf.layer_idx,
                    role=tf.role,
                    num_params=num_params,
                    orig_bytes=tf.num_bytes,
                    sensitivity=sens,
                    is_engram=is_engram,
                    options=tuple(opts),
                )
            )
        # If anatomy tracks an Engram table absent from sampled tensor forensics, include it.
        if anatomy.engram_bytes > seen_engram_bytes:
            rem_bytes = anatomy.engram_bytes - seen_engram_bytes
            rem_params = max(1, rem_bytes)  # Conservative 1 byte/param if stored in 8-bit MXFP8.
            items.append(_make_engram_item("engram_embedding_table", rem_params, rem_bytes, engram_formats))
        return items

    # Layer-level fallback when zero-GPU static anatomy has no sampled tensor forensics yet.
    for layer in anatomy.layers:
        if layer.params == 0:
            continue
        is_engram = layer.layer_type == "engram"
        if is_engram:
            items.append(
                _make_engram_item(
                    f"layer_{layer.layer_idx:03d}.engram",
                    layer.params,
                    layer.bytes_stored,
                    engram_formats,
                )
            )
            continue
        sens = _sensitivity_weight(layer.layer_type, layer.layer_idx, num_layers)
        # Structural prior: boundary layers and attention/GDN layers show heavier tails.
        est_kurt = 7.2 if layer.layer_type in ("mla", "attention", "gdn") else 4.8
        est_outlier = 6.8 if layer.layer_type in ("mla", "attention", "gdn") else 4.6
        if layer.layer_idx == 0 or layer.layer_idx == num_layers - 1:
            est_kurt += 2.0
            est_outlier += 2.5
        opts = []
        for fmt in formats:
            bpw = QUANT_FORMAT_SPECS[fmt]["bpw"]
            byte_cost = max(1, int(round(layer.params * bpw / 8.0)))
            rot_variants = [False, True] if (fmt != "BF16" and est_outlier >= outlier_rot_threshold) else [False]
            for hadamard in rot_variants:
                sqnr = _estimate_sqnr_db(
                    fmt,
                    kurtosis=est_kurt,
                    outlier_ratio=est_outlier,
                    hadamard=hadamard,
                )
                size_weight = math.log1p(layer.params / 1e6) + 0.5
                utility = sens * size_weight * (min(sqnr, 60.0) - (0.25 if hadamard else 0.0))
                opts.append(
                    QuantOption(
                        fmt=fmt,
                        hadamard=hadamard,
                        bpw=bpw,
                        byte_cost=byte_cost,
                        sqnr_db=sqnr,
                        utility=utility,
                    )
                )
        items.append(
            QuantItem(
                name=f"layer_{layer.layer_idx:03d}.{layer.layer_type}",
                layer_idx=layer.layer_idx,
                role=layer.layer_type,
                num_params=layer.params,
                orig_bytes=layer.bytes_stored,
                sensitivity=sens,
                is_engram=False,
                options=tuple(opts),
            )
        )

    accounted_engram = sum(it.orig_bytes for it in items if it.is_engram)
    if anatomy.engram_bytes > accounted_engram:
        rem = anatomy.engram_bytes - accounted_engram
        items.append(_make_engram_item("engram_embedding_table", max(1, rem), rem, engram_formats))
    return items


def _make_engram_item(
    name: str,
    num_params: int,
    orig_bytes: int,
    engram_formats: Sequence[str],
) -> QuantItem:
    sens = 0.45
    opts: list[QuantOption] = []
    for fmt in engram_formats:
        bpw = ENGRAM_FORMAT_SPECS[fmt]["bpw"]
        byte_cost = max(1, int(round(num_params * bpw / 8.0)))
        sqnr = _estimate_sqnr_db(fmt, kurtosis=3.5, outlier_ratio=4.0, hadamard=False, is_engram=True)
        size_weight = math.log1p(num_params / 1e6) + 0.5
        utility = sens * size_weight * min(sqnr, 60.0)
        opts.append(
            QuantOption(
                fmt=fmt,
                hadamard=False,
                bpw=bpw,
                byte_cost=byte_cost,
                sqnr_db=sqnr,
                utility=utility,
                is_engram=True,
            )
        )
    return QuantItem(
        name=name,
        layer_idx=None,
        role="engram",
        num_params=num_params,
        orig_bytes=orig_bytes,
        sensitivity=sens,
        is_engram=True,
        options=tuple(opts),
    )


def _prune_dominated_options(options: Sequence[QuantOption]) -> list[QuantOption]:
    """Keep only Pareto-undominated (lower cost or higher utility) options sorted by cost."""
    sorted_opts = sorted(options, key=lambda o: (o.byte_cost, -o.utility))
    kept: list[QuantOption] = []
    best_u = -1e18
    for opt in sorted_opts:
        if opt.utility > best_u + 1e-12:
            kept.append(opt)
            best_u = opt.utility
    return kept if kept else [sorted_opts[0]]


def _convex_hull_options(options: Sequence[QuantOption]) -> list[QuantOption]:
    """Compute upper concave envelope for optimal marginal-gain MCKP upgrades."""
    undom = _prune_dominated_options(options)
    if len(undom) <= 2:
        return undom
    hull: list[QuantOption] = []
    for opt in undom:
        while len(hull) >= 2:
            o1, o2 = hull[-2], hull[-1]
            dx1 = o2.byte_cost - o1.byte_cost
            dy1 = o2.utility - o1.utility
            dx2 = opt.byte_cost - o2.byte_cost
            dy2 = opt.utility - o2.utility
            if dy2 * dx1 >= dy1 * dx2 - 1e-12:
                hull.pop()
            else:
                break
        hull.append(opt)
    return hull


def solve_mckp(items: Sequence[QuantItem], budget_bytes: int) -> dict[str, QuantOption]:
    """Solve multiple-choice knapsack maximizing sensitivity-weighted SQNR within ``budget_bytes``.

    Uses exact dynamic programming (bucketed capacity) when ``len(items) <= 64`` and
    upper-hull marginal-gain greedy plus local improvement swaps for larger models.
    """
    if not items:
        return {}

    pruned = [(_prune_dominated_options(it.options), it) for it in items]
    min_total = sum(opts[0].byte_cost for opts, _ in pruned)
    if min_total > budget_bytes:
        # Infeasible even at minimum bitwidth; still return lowest-byte assignment truthfully.
        return {it.name: opts[0] for opts, it in pruned}

    slack = budget_bytes - min_total
    if len(items) <= 64 and slack > 0:
        buckets = 1024
        step = max(1.0, slack / buckets)
        dp: list[float] = [-1e18] * (buckets + 1)
        dp[0] = 0.0
        choice_table: list[list[int]] = []

        for opts, _it in pruned:
            base_c = opts[0].byte_cost
            base_u = opts[0].utility
            new_dp = [-1e18] * (buckets + 1)
            row_choice = [0] * (buckets + 1)
            deltas = [
                (idx, int(math.ceil((opt.byte_cost - base_c) / step)), opt.utility - base_u)
                for idx, opt in enumerate(opts)
            ]
            for cap in range(buckets + 1):
                best_val = -1e18
                best_idx = 0
                for idx, d_slot, d_util in deltas:
                    if d_slot <= cap and dp[cap - d_slot] > -1e17:
                        cand = dp[cap - d_slot] + d_util
                        if cand > best_val:
                            best_val = cand
                            best_idx = idx
                new_dp[cap] = best_val
                row_choice[cap] = best_idx
            dp = new_dp
            choice_table.append(row_choice)

        best_cap = max(range(buckets + 1), key=lambda c: dp[c])
        selected: dict[str, QuantOption] = {}
        rem_cap = best_cap
        for i in range(len(pruned) - 1, -1, -1):
            opts, it = pruned[i]
            opt_idx = choice_table[i][rem_cap]
            selected[it.name] = opts[opt_idx]
            d_slot = int(math.ceil((opts[opt_idx].byte_cost - opts[0].byte_cost) / step))
            rem_cap = max(0, rem_cap - d_slot)

        # Ensure strict byte budget compliance after ceiling discretization.
        selected = _enforce_budget_greedy_downgrade(pruned, selected, budget_bytes)
        return _fill_residual_slack(pruned, selected, budget_bytes)

    # Large-scale upper-hull marginal-gain greedy solver (exact dual of Lagrangian MCKP).
    hulls = [_convex_hull_options(opts) for opts, _ in pruned]
    chosen_idx = [0] * len(pruned)
    total_bytes = min_total

    import heapq

    heap: list[tuple[float, int, int]] = []
    for i, hull in enumerate(hulls):
        if len(hull) > 1:
            slope = (hull[1].utility - hull[0].utility) / max(1, hull[1].byte_cost - hull[0].byte_cost)
            heapq.heappush(heap, (-slope, i, 1))

    while heap:
        neg_slope, i, next_pos = heapq.heappop(heap)
        if neg_slope >= 0.0:
            break
        cur = hulls[i][chosen_idx[i]]
        nxt = hulls[i][next_pos]
        delta_b = nxt.byte_cost - cur.byte_cost
        if total_bytes + delta_b <= budget_bytes:
            total_bytes += delta_b
            chosen_idx[i] = next_pos
            if next_pos + 1 < len(hulls[i]):
                nn = hulls[i][next_pos + 1]
                slope = (nn.utility - nxt.utility) / max(1, nn.byte_cost - nxt.byte_cost)
                heapq.heappush(heap, (-slope, i, next_pos + 1))

    selected = {pruned[i][1].name: hulls[i][chosen_idx[i]] for i in range(len(pruned))}
    return _fill_residual_slack(pruned, selected, budget_bytes)


def _enforce_budget_greedy_downgrade(
    pruned: Sequence[tuple[list[QuantOption], QuantItem]],
    selected: dict[str, QuantOption],
    budget_bytes: int,
) -> dict[str, QuantOption]:
    total = sum(opt.byte_cost for opt in selected.values())
    if total <= budget_bytes:
        return selected
    result = dict(selected)
    while total > budget_bytes:
        best_move: tuple[float, str, QuantOption, int] | None = None
        for opts, it in pruned:
            cur = result[it.name]
            for opt in opts:
                if opt.byte_cost < cur.byte_cost:
                    loss_per_byte = (cur.utility - opt.utility) / max(1, cur.byte_cost - opt.byte_cost)
                    saved = cur.byte_cost - opt.byte_cost
                    if best_move is None or loss_per_byte < best_move[0]:
                        best_move = (loss_per_byte, it.name, opt, saved)
        if best_move is None:
            break
        _, name, opt, saved = best_move
        result[name] = opt
        total -= saved
    return result


def _fill_residual_slack(
    pruned: Sequence[tuple[list[QuantOption], QuantItem]],
    selected: dict[str, QuantOption],
    budget_bytes: int,
) -> dict[str, QuantOption]:
    """Use any remaining byte headroom for highest marginal-gain legal upgrades."""
    result = dict(selected)
    total = sum(opt.byte_cost for opt in result.values())
    improved = True
    while improved:
        improved = False
        best_move: tuple[float, str, QuantOption, int] | None = None
        for opts, it in pruned:
            cur = result[it.name]
            for opt in opts:
                extra = opt.byte_cost - cur.byte_cost
                gain = opt.utility - cur.utility
                if extra > 0 and gain > 1e-9 and total + extra <= budget_bytes:
                    slope = gain / extra
                    if best_move is None or slope > best_move[0]:
                        best_move = (slope, it.name, opt, extra)
        if best_move is not None:
            _, name, opt, extra = best_move
            result[name] = opt
            total += extra
            improved = True
    return result


def _estimate_kl_from_sqnr(weighted_sqnr_db: float, min_layer_sqnr_db: float) -> float:
    """Analytical surrogate mapping SQNR degradation to approximate logit KL delta."""
    # 35+ dB ~ near-lossless (<0.002 KL); 12 dB triggers noticeable KL drift.
    avg_term = 0.25 * math.exp(-max(0.0, weighted_sqnr_db - 10.0) / 5.2)
    tail_term = 0.12 * math.exp(-max(0.0, min_layer_sqnr_db - 8.0) / 4.5)
    return round(avg_term + tail_term, 6)


def propose_with_agy(
    anatomy: ModelAnatomyReport,
    *,
    hardware: HardwareSpec | None = None,
    model: str = "gemini-helium-xhigh",
    runner: Callable[[list[str], str], str] | None = None,
    timeout_s: float = 120.0,
) -> dict[str, Any]:
    """Request mixed-precision proposals from ``agy`` CLI using allowlisted high-tier models only."""
    if model not in ALLOWED_AGY_MODELS:
        raise ValueError(
            f"Model '{model}' is not permitted for QuantForge proposals. "
            f"Allowed: {ALLOWED_AGY_MODELS}"
        )
    summary = {
        "model_id": anatomy.model_id,
        "architecture": anatomy.architecture,
        "total_params": anatomy.total_params,
        "engram_bytes": anatomy.engram_bytes,
        "hardware": hardware.model_dump() if hardware else None,
        "high_outlier_tensors": [
            {"name": t.name, "role": t.role, "kurtosis": t.kurtosis, "outlier_ratio": t.outlier_ratio}
            for t in sorted(anatomy.tensor_forensics, key=lambda x: x.outlier_ratio, reverse=True)[:12]
        ],
    }
    prompt = (
        "Propose a JSON mixed-precision quantization plan covering format assignments "
        "(BF16, FP8_E4M3, MXFP4, NVFP4, INT4_G64, INT4_G32, INT3_G32, INT2_G32), "
        "hadamard rotation candidates, and engram table format. Return JSON only:\n"
        + json.dumps(summary, indent=2)
    )
    cmd = ["agy", "--model", model, "-p", prompt]
    if runner is not None:
        raw_out = runner(cmd, prompt)
    else:
        exe = shutil.which("agy")
        if exe is None:
            raise FileNotFoundError("agy CLI not found in PATH")
        proc = subprocess.run(
            [exe, "--model", model, "-p", prompt],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=True,
        )
        raw_out = proc.stdout
    try:
        parsed = json.loads(raw_out.strip())
    except json.JSONDecodeError:
        start = raw_out.find("{")
        end = raw_out.rfind("}")
        if start == -1 or end <= start:
            raise ValueError("agy proposal output did not contain valid JSON") from None
        parsed = json.loads(raw_out[start : end + 1])
    if not isinstance(parsed, dict):
        raise ValueError("agy proposal JSON must be an object")
    parsed["_proposal_model"] = model
    return parsed


def run_quant_forge(
    anatomy: ModelAnatomyReport,
    *,
    hardware: HardwareSpec | None = None,
    target_bpw_candidates: Sequence[float] = (8.0, 6.0, 5.0, 4.5, 4.0, 3.5),
    formats: Sequence[str] | None = None,
    include_software_fp4: bool = True,
    gate: ZeroRegressionGate | None = None,
    ledger: ParetoLedger | None = None,
    evaluator: Callable[[dict[str, Any]], dict[str, float]] | None = None,
) -> ParetoFrontier:
    """Run QuantForge MCKP search across target BPW ceilings and return a ``ParetoFrontier``."""
    avail_formats = _available_formats(formats, hardware, include_software_fp4=include_software_fp4)
    items = _build_items_from_forensics(anatomy, avail_formats)
    if not items:
        return ParetoFrontier(
            pillar="quant",
            trials=[],
            winning_config={},
            winning_summary="quant: no layers or tensors available to optimize",
        )

    wired_limit_bytes = (
        int(hardware.wired_limit_gb * (1024**3)) if hardware is not None else None
    )
    active_gate = gate
    if active_gate is None:
        active_gate = ZeroRegressionGate(
            thresholds=GateThresholds(
                max_kl_delta=0.05,
                max_memory_gb=hardware.wired_limit_gb if hardware is not None else None,
            )
        )

    total_params = max(1, sum(it.num_params for it in items))
    total_orig_bytes = max(1, sum(it.orig_bytes for it in items))
    engram_items = [it for it in items if it.is_engram]
    engram_orig_bytes = sum(it.orig_bytes for it in engram_items)

    # Also test an explicit wired-limit candidate when the target hardware is tighter than raw weights.
    candidate_budgets: list[tuple[str, int]] = [
        (f"bpw-{bpw:.2f}", int(round(total_params * bpw / 8.0))) for bpw in target_bpw_candidates
    ]
    if wired_limit_bytes is not None:
        safe_wired = int(wired_limit_bytes * 0.96)
        candidate_budgets.append(("wired-fit", safe_wired))

    trials: list[OptimizationTrial] = []
    seen_budgets: set[int] = set()
    for label, budget_bytes in candidate_budgets:
        if budget_bytes in seen_budgets or budget_bytes <= 0:
            continue
        seen_budgets.add(budget_bytes)
        assignment = solve_mckp(items, budget_bytes)

        achieved_bytes = sum(opt.byte_cost for opt in assignment.values())
        achieved_gb = achieved_bytes / (1024**3)
        achieved_bpw = achieved_bytes * 8.0 / total_params
        compression_ratio = total_orig_bytes / max(1, achieved_bytes)

        weight_sum = sum(it.sensitivity * (math.log1p(it.num_params / 1e6) + 0.5) for it in items)
        weighted_sqnr = sum(
            it.sensitivity * (math.log1p(it.num_params / 1e6) + 0.5) * assignment[it.name].sqnr_db
            for it in items
        ) / max(1e-9, weight_sum)
        min_sqnr = min(opt.sqnr_db for opt in assignment.values())

        format_counts: dict[str, int] = {}
        hadamard_layers: list[str] = []
        engram_plan: dict[str, str] = {}
        engram_after_bytes = 0
        for it in items:
            opt = assignment[it.name]
            format_counts[opt.fmt] = format_counts.get(opt.fmt, 0) + 1
            if opt.hadamard:
                hadamard_layers.append(it.name)
            if it.is_engram:
                engram_plan[it.name] = opt.fmt
                engram_after_bytes += opt.byte_cost

        config: dict[str, Any] = {
            "budget_label": label,
            "target_budget_gb": round(budget_bytes / (1024**3), 4),
            "achieved_bpw": round(achieved_bpw, 4),
            "format_counts": format_counts,
            "hadamard_tensors": hadamard_layers,
            "engram_format_plan": engram_plan,
            "engram_bytes_before": engram_orig_bytes,
            "engram_bytes_after": engram_after_bytes,
            "assignments": {
                name: {"format": opt.fmt, "hadamard": opt.hadamard, "sqnr_db": opt.sqnr_db}
                for name, opt in assignment.items()
            },
        }

        if evaluator is not None:
            metrics = dict(evaluator(config))
            metrics.setdefault("memory_gb", round(achieved_gb, 4))
            metrics.setdefault("achieved_bpw", round(achieved_bpw, 4))
            metrics.setdefault("weighted_sqnr_db", round(weighted_sqnr, 4))
            metrics.setdefault("compression_ratio", round(compression_ratio, 4))
            metrics.setdefault("min_sqnr_db", round(min_sqnr, 4))
            v_mode = "live_measured"
        else:
            est_kl = _estimate_kl_from_sqnr(weighted_sqnr, min_sqnr)
            metrics = {
                "memory_gb": round(achieved_gb, 4),
                "achieved_bpw": round(achieved_bpw, 4),
                "weighted_sqnr_db": round(weighted_sqnr, 4),
                "min_sqnr_db": round(min_sqnr, 4),
                "compression_ratio": round(compression_ratio, 4),
                "estimated_kl_proxy": est_kl,
                "proxy_mode": 1.0,
            }
            v_mode = "offline_analytical"

        accepted, reasons = active_gate.evaluate(metrics)
        trial = OptimizationTrial(
            pillar="quant",
            trial_id=f"quant-{label}",
            config=config,
            accepted=accepted,
            verification_mode=v_mode,
            metrics={k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))},
            reason="; ".join(reasons),
        )
        trials.append(trial)
        if ledger is not None:
            ledger.record(trial)

    objectives = {"memory_gb": "min", "weighted_sqnr_db": "max"}
    pareto = non_dominated_frontier(trials, objectives, accepted_only=True)
    winner = select_winner(pareto, objectives)
    if winner is None:
        summary = f"quant: 0/{len(trials)} trials accepted under active gate"
        return ParetoFrontier(pillar="quant", trials=trials, winning_config={}, winning_summary=summary)
    summary = (
        f"quant: winner={winner.trial_id} bpw={winner.metrics['achieved_bpw']:.2f} "
        f"mem={winner.metrics['memory_gb']:.2f}GB sqnr={winner.metrics['weighted_sqnr_db']:.2f}dB "
        f"({len(pareto)} non-dominated / {len(trials)} evaluated)"
    )
    return ParetoFrontier(
        pillar="quant",
        trials=trials,
        winning_config=dict(winner.config),
        winning_summary=summary,
    )
