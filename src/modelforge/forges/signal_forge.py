# SPDX-License-Identifier: Apache-2.0
"""SignalForge: SVD/PCA + Gram-Schmidt residual-stream steering vector extractor & search."""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from modelforge.judges.gate import GateThresholds, ZeroRegressionGate
from modelforge.judges.ledger import ParetoLedger, non_dominated_frontier, select_winner
from modelforge.schema import OptimizationTrial, ParetoFrontier


@dataclass(frozen=True)
class SteeringDirectionSet:
    """Extracted orthogonal contrastive directions across model layers."""

    primary_vectors: np.ndarray  # [L, D], unit-normalized per active layer
    principal_components: np.ndarray  # [L, K, D], orthonormal basis per layer
    explained_variance_ratio: np.ndarray  # [L, K]
    separation_scores: np.ndarray  # [L], Cohen's-d / Fisher separation along primary dir
    mean_diff_norms: np.ndarray  # [L]
    orthogonality_max_dot: float


@dataclass(frozen=True)
class SteeringExport:
    """Persisted steering artifact paths and summary metadata."""

    npz_path: Path | None
    metadata_path: Path | None
    target_behavior: str
    layer_start: int
    layer_end: int
    alpha: float
    metadata: dict[str, Any]


def gram_schmidt_orthogonalize(
    vectors: np.ndarray,
    *,
    protect_basis: np.ndarray | None = None,
    eps: float = 1e-10,
) -> np.ndarray:
    """Run two-pass modified Gram-Schmidt against ``protect_basis`` and row vectors.

    Parameters
    ----------
    vectors:
        Array of shape ``[K, D]`` to orthogonalize row-by-row.
    protect_basis:
        Optional array of shape ``[M, D]`` defining protected capability directions
        that are projected out before normalizing each candidate direction.
    """
    vecs = np.asarray(vectors, dtype=np.float64)
    if vecs.ndim != 2:
        raise ValueError(f"vectors must be 2D [K, D], got shape {vecs.shape}")
    k, d = vecs.shape

    protected: list[np.ndarray] = []
    if protect_basis is not None:
        pb = np.asarray(protect_basis, dtype=np.float64)
        if pb.ndim != 2 or pb.shape[1] != d:
            raise ValueError(f"protect_basis must have shape [M, {d}], got {pb.shape}")
        # Orthonormalize the protected subspace first.
        for row in pb:
            u = row.copy()
            for _ in range(2):
                for q in protected:
                    u -= float(np.dot(u, q)) * q
            norm = float(np.linalg.norm(u))
            if norm > eps:
                protected.append(u / norm)

    out = np.zeros((k, d), dtype=np.float64)
    kept_basis: list[np.ndarray] = list(protected)
    for i in range(k):
        v = vecs[i].copy()
        for _ in range(2):
            for q in kept_basis:
                v -= float(np.dot(v, q)) * q
        norm = float(np.linalg.norm(v))
        if norm > eps:
            unit = v / norm
            out[i] = unit
            kept_basis.append(unit)
    return out


def extract_contrastive_directions(
    pos_acts: np.ndarray,
    neg_acts: np.ndarray,
    *,
    num_components: int = 4,
    protect_dirs: np.ndarray | None = None,
    eps: float = 1e-10,
) -> SteeringDirectionSet:
    """Extract per-layer SVD/PCA + Gram-Schmidt orthogonal steering directions.

    Parameters
    ----------
    pos_acts, neg_acts:
        Residual-stream activations with shape ``[L, N, D]``.
    num_components:
        Number of principal contrastive directions retained per layer.
    protect_dirs:
        Optional protected subspace of shape ``[M, D]`` (shared across layers) or
        ``[L, M, D]`` (per-layer) orthogonalized out of every steering direction.
    """
    pos = np.asarray(pos_acts, dtype=np.float64)
    neg = np.asarray(neg_acts, dtype=np.float64)
    if pos.ndim != 3 or neg.ndim != 3:
        raise ValueError(f"Expected 3D [L, N, D] activations, got pos={pos.shape}, neg={neg.shape}")
    if pos.shape[0] != neg.shape[0] or pos.shape[2] != neg.shape[2]:
        raise ValueError(f"Layer/hidden dimension mismatch: pos={pos.shape}, neg={neg.shape}")
    if not (np.all(np.isfinite(pos)) and np.all(np.isfinite(neg))):
        raise ValueError("Activations contain non-finite values")
    if num_components <= 0:
        raise ValueError(f"num_components must be > 0, got {num_components}")

    num_layers, _, hidden_dim = pos.shape
    k = min(num_components, hidden_dim)

    primary = np.zeros((num_layers, hidden_dim), dtype=np.float64)
    pcs = np.zeros((num_layers, k, hidden_dim), dtype=np.float64)
    evr = np.zeros((num_layers, k), dtype=np.float64)
    sep_scores = np.zeros(num_layers, dtype=np.float64)
    mean_norms = np.zeros(num_layers, dtype=np.float64)
    max_protect_dot = 0.0

    for layer in range(num_layers):
        p_l = pos[layer]
        n_l = neg[layer]
        mean_diff = np.mean(p_l, axis=0) - np.mean(n_l, axis=0)
        mean_norms[layer] = float(np.linalg.norm(mean_diff))

        # Construct centered matrix: exact paired deltas when N matches, else pooled centered samples.
        if p_l.shape[0] == n_l.shape[0]:
            delta = p_l - n_l
            centered = delta - np.mean(delta, axis=0, keepdims=True)
        else:
            p_c = p_l - np.mean(p_l, axis=0, keepdims=True)
            n_c = n_l - np.mean(n_l, axis=0, keepdims=True)
            centered = np.concatenate([p_c, n_c], axis=0)

        # SVD extracts principal variance directions of the contrastive residual shift.
        _, singular_vals, vt = np.linalg.svd(centered, full_matrices=False)
        total_var = float(np.sum(singular_vals**2))
        n_sv = min(k, vt.shape[0])
        if total_var > eps:
            evr[layer, :n_sv] = (singular_vals[:n_sv] ** 2) / total_var

        # Build candidate matrix starting with the mean difference vector, followed by SVD PCs.
        candidates = np.zeros((k, hidden_dim), dtype=np.float64)
        candidates[0] = mean_diff
        for c_idx in range(1, k):
            if c_idx - 1 < vt.shape[0]:
                candidates[c_idx] = vt[c_idx - 1]

        layer_protect: np.ndarray | None = None
        if protect_dirs is not None:
            pd_arr = np.asarray(protect_dirs, dtype=np.float64)
            if pd_arr.ndim == 2:
                layer_protect = pd_arr
            elif pd_arr.ndim == 3 and pd_arr.shape[0] == num_layers:
                layer_protect = pd_arr[layer]
            else:
                raise ValueError(
                    f"protect_dirs must be [M, {hidden_dim}] or [{num_layers}, M, {hidden_dim}], got {pd_arr.shape}"
                )

        ortho = gram_schmidt_orthogonalize(candidates, protect_basis=layer_protect, eps=eps)
        pcs[layer] = ortho
        primary[layer] = ortho[0]

        if layer_protect is not None and float(np.linalg.norm(primary[layer])) > eps:
            p_norms = np.linalg.norm(layer_protect, axis=1, keepdims=True)
            valid_rows = p_norms[:, 0] > eps
            if np.any(valid_rows):
                p_unit = layer_protect[valid_rows] / p_norms[valid_rows]
                dots = np.abs(p_unit @ primary[layer])
                max_protect_dot = max(max_protect_dot, float(np.max(dots)))

        # Compute Cohen's-d separation along the orthogonalized primary direction.
        u = primary[layer]
        if float(np.linalg.norm(u)) > eps:
            p_proj = p_l @ u
            n_proj = n_l @ u
            pooled_std = math.sqrt(0.5 * (float(np.var(p_proj)) + float(np.var(n_proj))))
            sep_scores[layer] = (float(np.mean(p_proj)) - float(np.mean(n_proj))) / max(pooled_std, 1e-6)

    return SteeringDirectionSet(
        primary_vectors=primary,
        principal_components=pcs,
        explained_variance_ratio=evr,
        separation_scores=sep_scores,
        mean_diff_norms=mean_norms,
        orthogonality_max_dot=max_protect_dot,
    )


def apply_directional_ablation(
    acts: np.ndarray,
    direction: np.ndarray,
    alpha: float = 1.0,
) -> np.ndarray:
    """Apply rank-1 projection ``h' = h - alpha * <h, u> * u`` along unit direction ``u``."""
    h = np.asarray(acts, dtype=np.float64)
    u = np.asarray(direction, dtype=np.float64)
    norm = float(np.linalg.norm(u))
    if norm < 1e-12:
        return h.copy()
    u_unit = u / norm
    proj = np.tensordot(h, u_unit, axes=([-1], [0]))
    return h - alpha * proj[..., None] * u_unit


def export_steering_vectors(
    directions: SteeringDirectionSet,
    output_dir: str | Path,
    *,
    target_behavior: str,
    layer_start: int,
    layer_end: int,
    alpha: float,
    extra_metadata: dict[str, Any] | None = None,
) -> SteeringExport:
    """Export orthogonal steering vectors to ``.npz`` and companion JSON metadata."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = f"signal_{target_behavior.replace(' ', '_').lower()}"
    npz_path = out / f"{stem}.npz"
    meta_path = out / f"{stem}.json"

    layer_indices = np.arange(layer_start, layer_end + 1, dtype=np.int32)
    np.savez_compressed(
        npz_path,
        primary_vectors=directions.primary_vectors.astype(np.float32),
        principal_components=directions.principal_components.astype(np.float32),
        explained_variance_ratio=directions.explained_variance_ratio.astype(np.float32),
        separation_scores=directions.separation_scores.astype(np.float32),
        mean_diff_norms=directions.mean_diff_norms.astype(np.float32),
        layer_indices=layer_indices,
        alpha=np.array([alpha], dtype=np.float32),
    )

    metadata: dict[str, Any] = {
        "target_behavior": target_behavior,
        "layer_start": layer_start,
        "layer_end": layer_end,
        "alpha": alpha,
        "num_layers": int(directions.primary_vectors.shape[0]),
        "hidden_dim": int(directions.primary_vectors.shape[1]),
        "num_components": int(directions.principal_components.shape[1]),
        "orthogonality_max_dot": round(directions.orthogonality_max_dot, 8),
        "separation_scores": [round(float(x), 4) for x in directions.separation_scores],
        "npz_file": npz_path.name,
    }
    if extra_metadata:
        metadata.update(extra_metadata)
    meta_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    return SteeringExport(
        npz_path=npz_path,
        metadata_path=meta_path,
        target_behavior=target_behavior,
        layer_start=layer_start,
        layer_end=layer_end,
        alpha=alpha,
        metadata=metadata,
    )


def _proxy_evaluate(
    pos_acts: np.ndarray,
    neg_acts: np.ndarray,
    directions: SteeringDirectionSet,
    layer_start: int,
    layer_end: int,
    alpha: float,
) -> dict[str, float]:
    """Evaluate projection effectiveness and residual perturbation without a live model."""
    eps = 1e-8
    pos_shifts: list[float] = []
    neg_shifts: list[float] = []
    rel_perturbations: list[float] = []

    for l_idx in range(layer_start, layer_end + 1):
        u = directions.primary_vectors[l_idx]
        if float(np.linalg.norm(u)) < eps:
            continue
        p_after = apply_directional_ablation(pos_acts[l_idx], u, alpha=alpha)
        n_after = apply_directional_ablation(neg_acts[l_idx], u, alpha=alpha)
        # Measure reduction in residual gap between positive and negative cohorts.
        gap_before = abs(float(np.mean(pos_acts[l_idx] @ u) - np.mean(neg_acts[l_idx] @ u)))
        gap_after = abs(float(np.mean(p_after @ u) - np.mean(n_after @ u)))
        pos_shifts.append(1.0 - (gap_after / max(gap_before, eps)))

        p_norm = float(np.linalg.norm(pos_acts[l_idx]))
        n_norm = float(np.linalg.norm(neg_acts[l_idx]))
        p_rel = float(np.linalg.norm(p_after - pos_acts[l_idx])) / max(p_norm, eps)
        n_rel = float(np.linalg.norm(n_after - neg_acts[l_idx])) / max(n_norm, eps)
        neg_shifts.append(n_rel)
        rel_perturbations.append(0.5 * (p_rel + n_rel))

    suppression = float(np.clip(np.mean(pos_shifts) if pos_shifts else 0.0, 0.0, 1.0))
    mean_rel_pert = float(np.mean(rel_perturbations)) if rel_perturbations else 0.0
    # Conservative surrogate mapping off-target norm shift to approximate KL delta.
    est_kl = round(0.08 * (mean_rel_pert**2) * math.sqrt(max(1, layer_end - layer_start + 1)), 6)
    return {
        "behavior_suppression": round(suppression, 4),
        "estimated_kl_proxy": est_kl,
        "relative_perturbation": round(mean_rel_pert, 4),
        "proxy_mode": 1.0,
    }


def _candidate_layer_intervals(sep_scores: np.ndarray, max_intervals: int = 6) -> list[tuple[int, int]]:
    num_layers = int(sep_scores.shape[0])
    if num_layers <= 0:
        return []
    abs_sep = np.abs(sep_scores)
    peak = int(np.argmax(abs_sep))
    intervals: list[tuple[int, int]] = [(peak, peak)]
    for radius in (1, 2, 4):
        lo = max(0, peak - radius)
        hi = min(num_layers - 1, peak + radius)
        pair = (lo, hi)
        if pair not in intervals:
            intervals.append(pair)
    # Also include upper-middle contiguous block where semantic behaviors concentrate.
    mid_lo = max(0, num_layers // 3)
    mid_hi = min(num_layers - 1, max(mid_lo, (2 * num_layers) // 3))
    if (mid_lo, mid_hi) not in intervals:
        intervals.append((mid_lo, mid_hi))
    if num_layers > 2 and (0, num_layers - 1) not in intervals:
        intervals.append((0, num_layers - 1))
    return intervals[:max_intervals]


def run_signal_forge(
    pos_acts: np.ndarray,
    neg_acts: np.ndarray,
    *,
    target_behavior: str = "refusal_suppression",
    num_components: int = 4,
    protect_dirs: np.ndarray | None = None,
    layer_intervals: Sequence[tuple[int, int]] | None = None,
    alphas: Sequence[float] = (0.5, 0.75, 1.0, 1.25),
    evaluator: Callable[[int, int, float, SteeringDirectionSet], dict[str, float]] | None = None,
    gate: ZeroRegressionGate | None = None,
    ledger: ParetoLedger | None = None,
    output_dir: str | Path | None = None,
) -> tuple[ParetoFrontier, SteeringExport]:
    """Extract orthogonal contrastive directions and search ``(layer_interval, alpha)``."""
    directions = extract_contrastive_directions(
        pos_acts,
        neg_acts,
        num_components=num_components,
        protect_dirs=protect_dirs,
    )
    num_layers = int(directions.primary_vectors.shape[0])
    intervals = (
        [(max(0, lo), min(num_layers - 1, hi)) for lo, hi in layer_intervals]
        if layer_intervals is not None
        else _candidate_layer_intervals(directions.separation_scores)
    )
    active_gate = gate or ZeroRegressionGate(
        thresholds=GateThresholds(max_kl_delta=0.05, max_repetition_loops=0)
    )

    trials: list[OptimizationTrial] = []
    for l_start, l_end in intervals:
        if l_start > l_end:
            continue
        for alpha in alphas:
            if evaluator is not None:
                metrics = dict(evaluator(l_start, l_end, float(alpha), directions))
                v_mode = "live_measured"
            else:
                metrics = _proxy_evaluate(
                    np.asarray(pos_acts, dtype=np.float64),
                    np.asarray(neg_acts, dtype=np.float64),
                    directions,
                    l_start,
                    l_end,
                    float(alpha),
                )
                v_mode = "offline_analytical"
            metrics.setdefault("layer_span", float(l_end - l_start + 1))
            metrics.setdefault("alpha", float(alpha))
            accepted, reasons = active_gate.evaluate(metrics)
            trial_id = f"sig-L{l_start}_{l_end}-a{alpha:.2f}"
            config = {
                "target_behavior": target_behavior,
                "layer_start": l_start,
                "layer_end": l_end,
                "alpha": float(alpha),
                "orthogonality_max_dot": round(directions.orthogonality_max_dot, 8),
                "num_components": int(directions.principal_components.shape[1]),
            }
            trial = OptimizationTrial(
                pillar="signal",
                trial_id=trial_id,
                config=config,
                accepted=accepted,
                verification_mode=v_mode,
                metrics={k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))},
                reason="; ".join(reasons),
            )
            trials.append(trial)
            if ledger is not None:
                ledger.record(trial)

    # Optimize high suppression (when present) vs minimal KL drift.
    objectives: dict[str, Any] = {"kl_delta": "min"}
    if any("behavior_suppression" in t.metrics for t in trials):
        objectives["behavior_suppression"] = "max"
    elif any("score" in t.metrics for t in trials):
        objectives["score"] = "max"

    pareto = non_dominated_frontier(trials, objectives, accepted_only=True)
    winner = select_winner(pareto, objectives)
    if winner is not None:
        win_start = int(winner.config["layer_start"])
        win_end = int(winner.config["layer_end"])
        win_alpha = float(winner.config["alpha"])
        summary = (
            f"signal: winner={winner.trial_id} layers=[{win_start},{win_end}] "
            f"alpha={win_alpha:.2f} kl={winner.metrics.get('kl_delta', 0.0):.5f} "
            f"({len(pareto)} non-dominated / {len(trials)} evaluated)"
        )
        win_cfg = dict(winner.config)
    else:
        win_start = 0
        win_end = max(0, num_layers - 1)
        win_alpha = 0.0
        summary = f"signal: 0/{len(trials)} trials accepted under active gate"
        win_cfg = {}

    if output_dir is not None:
        export = export_steering_vectors(
            directions,
            output_dir,
            target_behavior=target_behavior,
            layer_start=win_start,
            layer_end=win_end,
            alpha=win_alpha,
            extra_metadata={"accepted": winner is not None, "winning_summary": summary},
        )
    else:
        export = SteeringExport(
            npz_path=None,
            metadata_path=None,
            target_behavior=target_behavior,
            layer_start=win_start,
            layer_end=win_end,
            alpha=win_alpha,
            metadata={"accepted": winner is not None, "winning_summary": summary},
        )

    frontier = ParetoFrontier(
        pillar="signal",
        trials=trials,
        winning_config=win_cfg,
        winning_summary=summary,
    )
    return frontier, export
