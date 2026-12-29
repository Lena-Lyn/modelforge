# SPDX-License-Identifier: Apache-2.0
"""RouteForge: layer-redundancy skipping, adaptive MoE top-k, and early-exit Pareto optimizer."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any

from modelforge.judges.gate import GateThresholds, ZeroRegressionGate
from modelforge.judges.ledger import ParetoLedger, non_dominated_frontier, select_winner
from modelforge.schema import (
    ActivationForensics,
    ModelAnatomyReport,
    MoeRoutingProfile,
    OptimizationTrial,
    ParetoFrontier,
)


def identify_redundant_layers(
    anatomy: ModelAnatomyReport,
    activations: ActivationForensics,
    *,
    velocity_threshold: float = 0.08,
    protect_boundary: int = 2,
    retrieval_protect_threshold: float = 0.70,
) -> list[dict[str, Any]]:
    """Rank merge/skip candidate layers using cosine velocity and retrieval protection."""
    num_layers = len(anatomy.layers)
    velocities = activations.layer_cosine_velocity
    if not velocities or num_layers == 0:
        return []

    protected_retrieval_layers = {
        hp.layer_idx for hp in activations.attention_heads if hp.retrieval_score >= retrieval_protect_threshold
    }

    candidates: list[dict[str, Any]] = []
    for l_idx, vel in enumerate(velocities):
        if l_idx >= num_layers:
            break
        if l_idx < protect_boundary or l_idx >= num_layers - max(1, protect_boundary):
            continue
        if l_idx in protected_retrieval_layers:
            continue
        layer = anatomy.layers[l_idx]
        if layer.layer_type == "engram":
            continue
        if vel <= velocity_threshold:
            candidates.append(
                {
                    "layer_idx": l_idx,
                    "layer_type": layer.layer_type,
                    "cosine_velocity": round(float(vel), 6),
                    "flops_saved": float(layer.active_flops_tok1),
                    "bytes_saved": int(layer.active_bytes_tok1),
                }
            )
    candidates.sort(key=lambda c: (c["cosine_velocity"], -c["flops_saved"]))
    return candidates


def compute_dynamic_topk_policy(
    moe_profiles: Sequence[MoeRoutingProfile],
    *,
    min_active_frac: float = 0.5,
    entropy_drop_factor: float = 0.75,
) -> tuple[dict[str, Any], float, float]:
    """Derive token-adaptive per-layer MoE ``top-k`` thresholds from routing entropy/Gini.

    Returns ``(policy_by_layer, avg_expert_saving_frac, perturbation_bound)``.
    """
    if not moe_profiles:
        return {}, 0.0, 0.0

    policy: dict[str, Any] = {}
    savings: list[float] = []
    perturbations: list[float] = []

    for prof in moe_profiles:
        max_ent = math.log(max(2, prof.num_experts))
        norm_ent = min(1.0, max(0.0, prof.entropy / max_ent))
        # High Gini and low normalized entropy indicate concentrated mass safe to prune.
        concentration = max(0.0, min(1.0, 0.5 * prof.gini + 0.5 * (1.0 - norm_ent)))
        k_min = max(1, int(math.ceil(prof.top_k * min_active_frac)))
        k_reduced = max(k_min, int(round(prof.top_k * (1.0 - 0.5 * concentration))))
        # Fraction of tokens predicted to qualify for reduced top-k.
        fast_token_frac = max(0.0, min(0.85, concentration * (1.0 + 0.3 * prof.cold_expert_frac)))
        exp_k = fast_token_frac * k_reduced + (1.0 - fast_token_frac) * prof.top_k
        save_frac = max(0.0, (prof.top_k - exp_k) / max(1, prof.top_k))
        # Conservative bound on omitted tail mass during low-entropy fast routing.
        layer_pert = save_frac * (0.04 + 0.14 * norm_ent)

        policy[str(prof.layer_idx)] = {
            "base_top_k": prof.top_k,
            "fast_top_k": k_reduced,
            "entropy_threshold": round(prof.entropy * entropy_drop_factor, 4),
            "gini_threshold": round(max(0.25, prof.gini * 0.9), 4),
            "expected_active_k": round(exp_k, 3),
            "expected_saving_frac": round(save_frac, 4),
            "estimated_perturbation": round(layer_pert, 5),
        }
        savings.append(save_frac)
        perturbations.append(layer_pert)

    avg_saving = sum(savings) / len(savings)
    cum_pert = math.sqrt(sum(p * p for p in perturbations))
    return policy, avg_saving, cum_pert


def run_route_forge(
    anatomy: ModelAnatomyReport,
    activations: ActivationForensics,
    *,
    velocity_thresholds: Sequence[float] = (0.03, 0.06, 0.10, 0.15),
    early_exit_fracs: Sequence[float] = (1.0, 0.92, 0.85),
    min_active_topk_fracs: Sequence[float] = (1.0, 0.75, 0.5),
    evaluator: Callable[[dict[str, Any]], dict[str, float]] | None = None,
    gate: ZeroRegressionGate | None = None,
    ledger: ParetoLedger | None = None,
) -> ParetoFrontier:
    """Build RouteForge Pareto frontier trading FLOPs/DRAM saved vs perturbation bound."""
    total_flops = max(1.0, float(anatomy.active_flops_tok1))
    total_bytes = max(1, int(anatomy.active_bytes_tok1))
    num_layers = len(anatomy.layers)
    moe_layers = [lp for lp in anatomy.layers if lp.layer_type == "moe"]
    moe_flop_share = sum(lp.active_flops_tok1 for lp in moe_layers) / total_flops
    moe_byte_share = sum(lp.active_bytes_tok1 for lp in moe_layers) / total_bytes

    active_gate = gate or ZeroRegressionGate(
        thresholds=GateThresholds(max_kl_delta=0.05)
    )

    trials: list[OptimizationTrial] = []
    seen_sigs: set[tuple[tuple[int, ...], int, float]] = set()

    for v_thresh in velocity_thresholds:
        redundant = identify_redundant_layers(anatomy, activations, velocity_threshold=v_thresh)
        skip_indices = sorted(c["layer_idx"] for c in redundant)
        skip_set = set(skip_indices)
        skip_flops = sum(c["flops_saved"] for c in redundant)
        skip_bytes = sum(c["bytes_saved"] for c in redundant)
        skip_pert = math.sqrt(sum(c["cosine_velocity"] ** 2 for c in redundant))

        for exit_frac in early_exit_fracs:
            exit_layer = max(1, int(math.ceil(num_layers * exit_frac))) if num_layers else 0
            exit_layers_dropped = [
                lp for lp in anatomy.layers[exit_layer:] if lp.layer_idx not in skip_set
            ]
            exit_flops = sum(lp.active_flops_tok1 for lp in exit_layers_dropped)
            exit_bytes = sum(lp.active_bytes_tok1 for lp in exit_layers_dropped)
            # Tail velocities quantify cost of exiting early before final normalization.
            tail_vels = activations.layer_cosine_velocity[exit_layer:] if activations.layer_cosine_velocity else []
            exit_pert = (
                math.sqrt(sum(v * v for v in tail_vels))
                if tail_vels
                else (1.0 - exit_frac) * 0.8
            )

            for topk_frac in min_active_topk_fracs:
                sig = (tuple(skip_indices), exit_layer, round(topk_frac, 3))
                if sig in seen_sigs:
                    continue
                seen_sigs.add(sig)

                if topk_frac >= 0.999 or not activations.moe_routing:
                    topk_policy: dict[str, Any] = {}
                    topk_save = 0.0
                    topk_pert = 0.0
                else:
                    topk_policy, topk_save, topk_pert = compute_dynamic_topk_policy(
                        activations.moe_routing,
                        min_active_frac=topk_frac,
                    )

                # Combine savings cleanly without double-counting skipped MoE layers.
                rem_moe_share = max(0.0, moe_flop_share - (skip_flops + exit_flops) / total_flops * moe_flop_share)
                rem_moe_b_share = max(0.0, moe_byte_share - (skip_bytes + exit_bytes) / total_bytes * moe_byte_share)
                flops_saved_pct = min(95.0, ((skip_flops + exit_flops) / total_flops + topk_save * rem_moe_share) * 100.0)
                dram_saved_pct = min(95.0, ((skip_bytes + exit_bytes) / total_bytes + topk_save * rem_moe_b_share) * 100.0)
                total_pert = math.sqrt(skip_pert**2 + exit_pert**2 + topk_pert**2)

                config: dict[str, Any] = {
                    "velocity_threshold": v_thresh,
                    "skip_layers": skip_indices,
                    "early_exit_layer": exit_layer,
                    "early_exit_frac": exit_frac,
                    "min_active_topk_frac": topk_frac,
                    "dynamic_topk_policy": topk_policy,
                }
                if evaluator is not None:
                    metrics = dict(evaluator(config))
                    metrics.setdefault("flops_saved_pct", round(flops_saved_pct, 3))
                    metrics.setdefault("dram_saved_pct", round(dram_saved_pct, 3))
                    metrics.setdefault("perturbation_bound", round(total_pert, 5))
                    v_mode = "live_measured"
                else:
                    est_kl = round(0.18 * (total_pert**1.6), 6)
                    metrics = {
                        "flops_saved_pct": round(flops_saved_pct, 3),
                        "dram_saved_pct": round(dram_saved_pct, 3),
                        "perturbation_bound": round(total_pert, 5),
                        "estimated_kl_proxy": est_kl,
                        "proxy_mode": 1.0,
                    }
                    v_mode = "offline_analytical"

                accepted, reasons = active_gate.evaluate(metrics)
                trial_id = f"route-v{v_thresh:.2f}-e{int(exit_frac * 100)}-k{int(topk_frac * 100)}"
                trial = OptimizationTrial(
                    pillar="route",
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

    objectives = {"flops_saved_pct": "max", "dram_saved_pct": "max", "perturbation_bound": "min"}
    pareto = non_dominated_frontier(trials, objectives, accepted_only=True)
    winner = select_winner(pareto, objectives)
    if winner is None:
        return ParetoFrontier(
            pillar="route",
            trials=trials,
            winning_config={},
            winning_summary=f"route: 0/{len(trials)} trials accepted under active gate",
        )
    summary = (
        f"route: winner={winner.trial_id} flops_saved={winner.metrics['flops_saved_pct']:.1f}% "
        f"dram_saved={winner.metrics['dram_saved_pct']:.1f}% "
        f"pert_bound={winner.metrics['perturbation_bound']:.4f}"
    )
    return ParetoFrontier(
        pillar="route",
        trials=trials,
        winning_config=dict(winner.config),
        winning_summary=summary,
    )
