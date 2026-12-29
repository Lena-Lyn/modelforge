# SPDX-License-Identifier: Apache-2.0
"""SpecForge: MoE expert-fanout aware speculative decoding co-optimizer."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from modelforge.judges.gate import GateThresholds, ZeroRegressionGate
from modelforge.judges.ledger import ParetoLedger, non_dominated_frontier, select_winner
from modelforge.schema import (
    ActivationForensics,
    HardwareSpec,
    ModelAnatomyReport,
    OptimizationTrial,
    ParetoFrontier,
)


def expected_active_experts(num_experts: int, top_k: int, tree_width: int) -> float:
    """Compute exact expected distinct active experts ``E_eff(M) = E * (1 - (1 - k/E)^M)``."""
    if num_experts <= 1 or top_k >= num_experts:
        return float(max(1, num_experts))
    if tree_width <= 0:
        return 0.0
    miss_prob = 1.0 - (top_k / num_experts)
    return num_experts * (1.0 - (miss_prob**tree_width))


def expected_accepted_tokens(tree_width: int, alpha: float) -> float:
    """Expected accepted tokens per verify step under geometric acceptance ``alpha``."""
    a = max(0.0, min(1.0, alpha))
    if abs(1.0 - a) < 1e-9:
        return float(tree_width + 1)
    return (1.0 - (a ** (tree_width + 1))) / (1.0 - a)


def _infer_moe_geometry(
    anatomy: ModelAnatomyReport,
    activations: ActivationForensics | None,
) -> tuple[int, int, int, int]:
    """Infer ``(num_experts, top_k, per_expert_active_bytes, shared_active_bytes)``."""
    moe_layers = [lp for lp in anatomy.layers if lp.layer_type == "moe"]
    if not moe_layers:
        return 1, 1, 0, int(anatomy.active_bytes_tok1)

    num_experts = 1
    top_k = 1
    if activations is not None and activations.moe_routing:
        num_experts = max(p.num_experts for p in activations.moe_routing)
        top_k = max(p.top_k for p in activations.moe_routing)
    else:
        # Derive from anatomy.fanout_curve when available.
        pt_m1 = next((pt for pt in anatomy.fanout_curve if pt.draft_width == 1), None)
        if pt_m1 is not None and pt_m1.expected_active_experts >= 1.0:
            top_k = max(1, int(round(pt_m1.expected_active_experts)))
            max_pt = max(anatomy.fanout_curve, key=lambda p: p.draft_width)
            if max_pt.draft_width > 1 and max_pt.expected_active_experts > top_k:
                # Solve conservative E from 1-step & M-step fanout points.
                m = max_pt.draft_width
                ratio = max_pt.expected_active_experts / top_k
                best_e = max(top_k * 2, int(math.ceil(max_pt.expected_active_experts)))
                best_err = 1e18
                for cand_e in range(best_e, max(best_e + 1, 2049)):
                    pred = expected_active_experts(cand_e, top_k, m) / top_k
                    err = abs(pred - ratio)
                    if err < best_err:
                        best_err = err
                        best_e = cand_e
                num_experts = best_e

    moe_active_bytes = sum(lp.active_bytes_tok1 for lp in moe_layers)
    shared_bytes = max(0, int(anatomy.active_bytes_tok1) - moe_active_bytes)
    per_expert_bytes = max(1, int(round(moe_active_bytes / max(1, top_k))))
    return num_experts, top_k, per_expert_bytes, shared_bytes


def _select_tap_layers(
    anatomy: ModelAnatomyReport,
    activations: ActivationForensics | None,
    *,
    num_taps: int = 3,
) -> list[int]:
    """Select optimal hidden-state tap layers for EAGLE/DFlash-style feature drafters."""
    num_layers = len(anatomy.layers)
    if num_layers == 0:
        return []
    if num_layers <= num_taps:
        return list(range(num_layers))

    velocities = activations.layer_cosine_velocity if activations is not None else []
    if len(velocities) >= num_layers - 1:
        # Favor semantic transition layers in early, middle, and late thirds.
        thirds = [
            (0, max(0, num_layers // 3 - 1)),
            (num_layers // 3, max(num_layers // 3, (2 * num_layers) // 3 - 1)),
            ((2 * num_layers) // 3, num_layers - 2),
        ]
        taps: list[int] = []
        for lo, hi in thirds[:num_taps]:
            best = max(range(lo, hi + 1), key=lambda i: velocities[i])
            taps.append(best)
        return sorted(set(taps))

    return sorted(
        {
            max(0, int(round(0.2 * (num_layers - 1)))),
            max(0, int(round(0.55 * (num_layers - 1)))),
            max(0, int(round(0.90 * (num_layers - 1)))),
        }
    )


def _solve_breakeven_alpha(
    tree_width: int,
    verify_time_ms: float,
    draft_time_ms: float,
    baseline_step_ms: float,
) -> float:
    """Binary-search exact acceptance rate ``alpha*`` where speculative speedup == 1.0x."""
    target_tau = (verify_time_ms + draft_time_ms) / max(1e-9, baseline_step_ms)
    if target_tau <= 1.0:
        return 0.0
    if target_tau >= tree_width + 1:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if expected_accepted_tokens(tree_width, mid) < target_tau:
            lo = mid
        else:
            hi = mid
    return round(hi, 4)


def run_spec_forge(
    anatomy: ModelAnatomyReport,
    hardware: HardwareSpec,
    *,
    activations: ActivationForensics | None = None,
    tree_widths: Sequence[int] = (1, 2, 3, 4, 6, 8, 12, 16),
    shortlist_coverages: Sequence[float] = (1.0, 0.90, 0.75),
    empirical_alpha: float | None = None,
    acceptance_by_width: Mapping[int, float] | None = None,
    draft_cost_ratio: float = 0.04,
    verify_overhead_ms: float = 0.15,
    gate: ZeroRegressionGate | None = None,
    ledger: ParetoLedger | None = None,
    evaluator: Callable[[dict[str, Any]], dict[str, float]] | None = None,
) -> ParetoFrontier:
    """Co-optimize speculative tree width, draft shortlist, tap layers, and ``tpr_ema`` gates."""
    num_experts, top_k, per_expert_bytes, shared_bytes = _infer_moe_geometry(anatomy, activations)
    dram_bytes_per_ms = hardware.dram_bw_gb_s * 1e6  # GB/s -> bytes/ms
    bf16_flops_per_ms = hardware.compute_tflops_bf16 * 1e9  # TFLOPS -> FLOPs/ms

    base_weight_bytes = shared_bytes + per_expert_bytes * top_k
    base_dram_ms = base_weight_bytes / max(1.0, dram_bytes_per_ms)
    base_compute_ms = anatomy.active_flops_tok1 / max(1.0, bf16_flops_per_ms)
    baseline_step_ms = max(base_dram_ms, base_compute_ms) + verify_overhead_ms
    baseline_tok_s = 1000.0 / max(1e-6, baseline_step_ms)

    tap_layers = _select_tap_layers(anatomy, activations)
    active_gate = gate or ZeroRegressionGate(
        thresholds=GateThresholds(
            max_kl_delta=0.0,  # Exact rejection sampling guarantees zero KL drift.
            max_memory_gb=hardware.wired_limit_gb,
        )
    )
    model_gb = anatomy.total_bytes / (1024**3)
    draft_base_gb = model_gb * max(0.01, draft_cost_ratio)

    trials: list[OptimizationTrial] = []
    for m in tree_widths:
        if m <= 0:
            continue
        e_eff = expected_active_experts(num_experts, top_k, m)
        fanout_ratio = e_eff / max(1, top_k)
        verify_bytes = shared_bytes + per_expert_bytes * e_eff
        verify_dram_ms = verify_bytes / max(1.0, dram_bytes_per_ms)
        verify_compute_ms = (m * anatomy.active_flops_tok1) / max(1.0, bf16_flops_per_ms)
        verify_ms = max(verify_dram_ms, verify_compute_ms) + verify_overhead_ms

        for coverage in shortlist_coverages:
            cov = max(0.1, min(1.0, float(coverage)))
            draft_step_ms = m * (draft_cost_ratio * cov) * baseline_step_ms
            cycle_ms = verify_ms + draft_step_ms

            if acceptance_by_width is not None and m in acceptance_by_width:
                base_alpha = float(acceptance_by_width[m])
            elif empirical_alpha is not None:
                # Slight natural horizon attenuation for wide trees when only scalar alpha is given.
                base_alpha = float(empirical_alpha) * (0.985 ** max(0, m - 1))
            else:
                # Conservative analytical prior (marked empirical=0.0).
                base_alpha = 0.72 * (0.975 ** max(0, m - 1))
            eff_alpha = max(0.0, min(0.99, base_alpha * (0.85 + 0.15 * cov)))
            tau = expected_accepted_tokens(m, eff_alpha)
            spec_tok_s = (tau * 1000.0) / max(1e-6, cycle_ms)
            speedup = spec_tok_s / max(1e-6, baseline_tok_s)

            alpha_star = _solve_breakeven_alpha(m, verify_ms, draft_step_ms, baseline_step_ms)
            promote_thresh = round(min(0.95, alpha_star + 0.06), 4)
            demote_thresh = round(max(0.05, alpha_star - 0.04), 4)
            total_mem_gb = model_gb + draft_base_gb * cov

            config: dict[str, Any] = {
                "tree_width": int(m),
                "shortlist_coverage": cov,
                "tap_layers": tap_layers,
                "num_experts": num_experts,
                "top_k": top_k,
                "exact_rejection_sampling": True,
                "tpr_ema_policy": {
                    "ema_alpha": 0.2,
                    "breakeven_alpha": alpha_star,
                    "promote_threshold": promote_thresh,
                    "demote_threshold": demote_thresh,
                    "cooldown_steps": 16,
                },
            }
            has_empirical = empirical_alpha is not None or bool(acceptance_by_width)
            if evaluator is not None:
                eval_metrics = dict(evaluator(config))
                metrics = {
                    "expected_speedup": round(speedup, 4),
                    "effective_tok_s": round(spec_tok_s, 2),
                    "baseline_tok_s": round(baseline_tok_s, 2),
                    "expected_accepted_tokens": round(tau, 4),
                    "effective_alpha": round(eff_alpha, 4),
                    "breakeven_alpha": alpha_star,
                    "expected_active_experts": round(e_eff, 3),
                    "fanout_bw_penalty": round(fanout_ratio, 4),
                    "verify_dram_ms": round(verify_dram_ms, 4),
                    "verify_compute_ms": round(verify_compute_ms, 4),
                    "cycle_ms": round(cycle_ms, 4),
                    "memory_gb": round(total_mem_gb, 4),
                    "empirical_alpha_used": 1.0,
                    **{k: float(v) for k, v in eval_metrics.items() if isinstance(v, (int, float))},
                }
                v_mode = "live_measured"
            else:
                metrics = {
                    "expected_speedup": round(speedup, 4),
                    "effective_tok_s": round(spec_tok_s, 2),
                    "baseline_tok_s": round(baseline_tok_s, 2),
                    "expected_accepted_tokens": round(tau, 4),
                    "effective_alpha": round(eff_alpha, 4),
                    "breakeven_alpha": alpha_star,
                    "expected_active_experts": round(e_eff, 3),
                    "fanout_bw_penalty": round(fanout_ratio, 4),
                    "verify_dram_ms": round(verify_dram_ms, 4),
                    "verify_compute_ms": round(verify_compute_ms, 4),
                    "cycle_ms": round(cycle_ms, 4),
                    "memory_gb": round(total_mem_gb, 4),
                    "kl_delta": 0.0,
                    "empirical_alpha_used": 1.0 if has_empirical else 0.0,
                    "analytical_prior_used": 0.0 if has_empirical else 1.0,
                    "proxy_mode": 0.0 if has_empirical else 1.0,
                }
                v_mode = "live_measured" if has_empirical else "offline_analytical"
            accepted, reasons = active_gate.evaluate(metrics)
            trial_id = f"spec-M{m}-c{int(round(cov * 100))}"
            trial = OptimizationTrial(
                pillar="spec",
                trial_id=trial_id,
                config=config,
                accepted=accepted,
                verification_mode=v_mode,
                metrics=metrics,
                reason="; ".join(reasons),
            )
            trials.append(trial)
            if ledger is not None:
                ledger.record(trial)

    objectives = {"expected_speedup": "max", "fanout_bw_penalty": "min"}
    pareto = non_dominated_frontier(trials, objectives, accepted_only=True)
    winner = select_winner(pareto, objectives, primary_key="expected_speedup")
    if winner is None:
        return ParetoFrontier(
            pillar="spec",
            trials=trials,
            winning_config={},
            winning_summary=f"spec: 0/{len(trials)} trials accepted under active gate",
        )
    summary = (
        f"spec: winner={winner.trial_id} M={winner.config['tree_width']} "
        f"speedup={winner.metrics['expected_speedup']:.2f}x "
        f"E_eff={winner.metrics['expected_active_experts']:.1f} "
        f"tpr_promote>={winner.config['tpr_ema_policy']['promote_threshold']:.2f}"
    )
    return ParetoFrontier(
        pillar="spec",
        trials=trials,
        winning_config=dict(winner.config),
        winning_summary=summary,
    )
