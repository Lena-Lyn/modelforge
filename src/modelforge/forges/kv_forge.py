# SPDX-License-Identifier: Apache-2.0
"""KVForge: heterogeneous per-layer KV precision, sliding-window, and sparse Top-K optimizer."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from modelforge.judges.gate import GateThresholds, ZeroRegressionGate
from modelforge.judges.ledger import ParetoLedger, non_dominated_frontier, select_winner
from modelforge.schema import (
    ActivationForensics,
    AttentionHeadProfile,
    ModelAnatomyReport,
    OptimizationTrial,
    ParetoFrontier,
)


@dataclass(frozen=True)
class KVOption:
    """Candidate KV compression configuration for one attention/MLA layer."""

    bits: int
    window: int | None
    topk_budget: int | None
    bytes_at_ctx: int
    recall_retained: float
    utility: float


@dataclass(frozen=True)
class KVLayerInfo:
    """Aggregated retrieval and sink profile for a single KV-bearing layer."""

    layer_idx: int
    kv_bytes_per_tok: int
    mean_entropy: float
    max_retrieval: float
    mean_retrieval: float
    max_sink_mass: float
    num_heads: int
    protected_head_frac: float
    local_head_frac: float
    synthesized_prior: bool


def _aggregate_kv_layers(
    anatomy: ModelAnatomyReport,
    activations: ActivationForensics | None,
) -> list[KVLayerInfo]:
    kv_layers = [lp for lp in anatomy.layers if lp.kv_bytes_per_tok > 0]
    if not kv_layers:
        return []

    by_layer: dict[int, list[AttentionHeadProfile]] = defaultdict(list)
    if activations is not None:
        for hp in activations.attention_heads:
            by_layer[hp.layer_idx].append(hp)

    total_layers = max(1, len(anatomy.layers))
    infos: list[KVLayerInfo] = []
    for lp in kv_layers:
        heads = by_layer.get(lp.layer_idx)
        if heads:
            mean_ent = sum(h.entropy for h in heads) / len(heads)
            max_ret = max(h.retrieval_score for h in heads)
            mean_ret = sum(h.retrieval_score for h in heads) / len(heads)
            max_sink = max(h.sink_mass for h in heads)
            prot_frac = sum(
                1 for h in heads if h.retrieval_score >= 0.65 or h.sink_mass >= 0.35
            ) / len(heads)
            local_frac = sum(
                1 for h in heads if h.retrieval_score < 0.30 and h.sink_mass < 0.20
            ) / len(heads)
            infos.append(
                KVLayerInfo(
                    layer_idx=lp.layer_idx,
                    kv_bytes_per_tok=lp.kv_bytes_per_tok,
                    mean_entropy=mean_ent,
                    max_retrieval=max_ret,
                    mean_retrieval=mean_ret,
                    max_sink_mass=max_sink,
                    num_heads=len(heads),
                    protected_head_frac=prot_frac,
                    local_head_frac=local_frac,
                    synthesized_prior=False,
                )
            )
        else:
            # Conservative structural prior when live attention head telemetry is absent.
            rel_pos = lp.layer_idx / max(1, total_layers - 1)
            is_boundary = lp.layer_idx <= 1 or lp.layer_idx >= total_layers - 2
            max_ret = 0.85 if is_boundary or (0.25 <= rel_pos <= 0.75 and lp.layer_idx % 4 == 0) else 0.42
            mean_ret = max_ret * 0.6
            max_sink = 0.45 if is_boundary else 0.22
            prot_frac = 0.5 if max_ret >= 0.65 else 0.2
            local_frac = 0.25 if max_ret >= 0.65 else 0.55
            infos.append(
                KVLayerInfo(
                    layer_idx=lp.layer_idx,
                    kv_bytes_per_tok=lp.kv_bytes_per_tok,
                    mean_entropy=1.8 if max_ret >= 0.65 else 0.9,
                    max_retrieval=max_ret,
                    mean_retrieval=mean_ret,
                    max_sink_mass=max_sink,
                    num_heads=0,
                    protected_head_frac=prot_frac,
                    local_head_frac=local_frac,
                    synthesized_prior=True,
                )
            )
    return infos


def _effective_precision_recall(bits: int, max_retrieval: float, max_sink: float) -> float:
    """Fraction of retrieval quality retained at KV quantization precision ``bits``."""
    sensitivity = 0.35 + 0.65 * max(max_retrieval, max_sink * 0.9)
    if bits >= 16:
        return 1.0
    if bits == 8:
        loss = 0.004 * sensitivity
    elif bits == 4:
        loss = 0.032 * sensitivity
    elif bits == 2:
        loss = 0.145 * sensitivity
    else:
        loss = 0.08 * sensitivity
    return max(0.0, 1.0 - loss)


def _window_recall(window: int | None, ctx_tokens: int, mean_retrieval: float, max_retrieval: float) -> float:
    if window is None or window >= ctx_tokens:
        return 1.0
    coverage = window / max(1, ctx_tokens)
    # Retrieval-heavy layers degrade strongly when old context is evicted.
    ret_factor = 0.25 + 0.75 * (0.5 * mean_retrieval + 0.5 * max_retrieval)
    return max(0.0, 1.0 - ret_factor * (1.0 - coverage) ** 1.15)


def _topk_recall(topk: int | None, ctx_tokens: int, mean_entropy: float) -> float:
    if topk is None or topk >= ctx_tokens:
        return 1.0
    frac = topk / max(1, ctx_tokens)
    # Higher entropy heads spread mass across more tokens, making aggressive Top-K costlier.
    entropy_scale = min(1.8, 0.55 + 0.35 * mean_entropy)
    return max(0.0, 1.0 - 0.12 * entropy_scale * max(0.0, 1.0 - frac**0.35))


def _build_layer_options(info: KVLayerInfo, target_ctx_tokens: int) -> list[KVOption]:
    base_bytes = info.kv_bytes_per_tok * target_ctx_tokens
    weight = 0.4 + info.max_retrieval + 0.4 * info.max_sink_mass

    # Protect sink/retrieval-heavy layers by limiting lowest admissible precision and eviction.
    bit_choices = (16, 8, 4) if info.max_retrieval >= 0.70 else (16, 8, 4, 2)
    raw_windows: list[int | None] = [None]
    for w in (32768, 16384, 8192, 4096, 2048):
        if w < target_ctx_tokens:
            if info.max_retrieval >= 0.75 and w < 8192:
                continue
            raw_windows.append(w)
    raw_topks: list[int | None] = [None]
    if info.max_retrieval < 0.70:
        for k in (4096, 2048, 1024, 512):
            if k < target_ctx_tokens:
                raw_topks.append(k)
    elif target_ctx_tokens > 8192:
        raw_topks.append(min(target_ctx_tokens, 4096))

    options: list[KVOption] = []
    for bits in bit_choices:
        bit_scale = bits / 16.0
        for window in raw_windows:
            effective_ctx = target_ctx_tokens if window is None else min(window, target_ctx_tokens)
            # Blend protected head fraction at higher bits (minimum 8-bit) for exact heterogeneous KV.
            if bits < 8 and info.protected_head_frac > 0.0:
                eff_bit_scale = info.protected_head_frac * 0.5 + (1.0 - info.protected_head_frac) * bit_scale
                prec_recall = (
                    info.protected_head_frac * _effective_precision_recall(8, info.max_retrieval, info.max_sink_mass)
                    + (1.0 - info.protected_head_frac) * _effective_precision_recall(bits, info.max_retrieval, info.max_sink_mass)
                )
            else:
                eff_bit_scale = bit_scale
                prec_recall = _effective_precision_recall(bits, info.max_retrieval, info.max_sink_mass)

            win_rec = _window_recall(window, target_ctx_tokens, info.mean_retrieval, info.max_retrieval)
            for topk in raw_topks:
                if topk is not None and topk >= effective_ctx:
                    continue
                # Physical KV cache stores window tokens; Top-K reduces attention-read bandwidth
                # and enables sparse paging overhead reduction when paired with window eviction.
                bytes_at_ctx = max(1, int(round(info.kv_bytes_per_tok * effective_ctx * eff_bit_scale)))
                if topk is not None and window is None:
                    # Sparse KV cache retention (sink + Top-K landmark pool) caps resident entries.
                    bytes_at_ctx = max(
                        1,
                        int(round(info.kv_bytes_per_tok * min(effective_ctx, topk * 2) * eff_bit_scale)),
                    )
                topk_rec = _topk_recall(topk, effective_ctx, info.mean_entropy)
                recall = prec_recall * win_rec * topk_rec
                options.append(
                    KVOption(
                        bits=bits,
                        window=window,
                        topk_budget=topk,
                        bytes_at_ctx=min(base_bytes, bytes_at_ctx),
                        recall_retained=round(recall, 6),
                        utility=weight * recall,
                    )
                )

    # Prune strictly dominated options (higher cost with <= utility).
    sorted_opts = sorted(options, key=lambda o: (o.bytes_at_ctx, -o.utility))
    kept: list[KVOption] = []
    best_u = -1e18
    for opt in sorted_opts:
        if opt.utility > best_u + 1e-9:
            kept.append(opt)
            best_u = opt.utility
    return kept


def _solve_kv_budget(
    layer_infos: Sequence[KVLayerInfo],
    layer_opts: dict[int, list[KVOption]],
    budget_bytes: int,
) -> dict[int, KVOption]:
    """Allocate heterogeneous KV configs via marginal-gain greedy upgrades."""
    chosen: dict[int, KVOption] = {info.layer_idx: layer_opts[info.layer_idx][0] for info in layer_infos}
    total_bytes = sum(opt.bytes_at_ctx for opt in chosen.values())

    while True:
        best: tuple[float, int, KVOption, int] | None = None
        for info in layer_infos:
            cur = chosen[info.layer_idx]
            for opt in layer_opts[info.layer_idx]:
                extra = opt.bytes_at_ctx - cur.bytes_at_ctx
                gain = opt.utility - cur.utility
                if extra > 0 and gain > 1e-9 and total_bytes + extra <= budget_bytes:
                    slope = gain / extra
                    if best is None or slope > best[0]:
                        best = (slope, info.layer_idx, opt, extra)
        if best is None:
            break
        _, layer_idx, opt, extra = best
        chosen[layer_idx] = opt
        total_bytes += extra
    return chosen


def run_kv_forge(
    anatomy: ModelAnatomyReport,
    activations: ActivationForensics | None = None,
    *,
    target_ctx_tokens: int = 131072,
    memory_ceiling_gb: float | None = None,
    budget_fractions: Sequence[float] = (1.0, 0.75, 0.55, 0.40, 0.25, 0.15),
    gate: ZeroRegressionGate | None = None,
    ledger: ParetoLedger | None = None,
    evaluator: Callable[[dict[str, Any]], dict[str, float]] | None = None,
) -> ParetoFrontier:
    """Synthesize heterogeneous per-layer KV precision, window, and Top-K Pareto frontier."""
    if target_ctx_tokens <= 0:
        raise ValueError(f"target_ctx_tokens must be > 0, got {target_ctx_tokens}")
    infos = _aggregate_kv_layers(anatomy, activations)
    if not infos:
        return ParetoFrontier(
            pillar="kv",
            trials=[],
            winning_config={},
            winning_summary="kv: model has zero KV-cache layers (pure linear/recurrent state)",
        )

    baseline_bytes = sum(info.kv_bytes_per_tok * target_ctx_tokens for info in infos)
    baseline_gb = baseline_bytes / (1024**3)
    layer_opts = {info.layer_idx: _build_layer_options(info, target_ctx_tokens) for info in infos}
    synthesized_any = any(info.synthesized_prior for info in infos)

    active_gate = gate or ZeroRegressionGate(
        thresholds=GateThresholds(
            min_needle_recall=0.90,
            max_kv_memory_gb=memory_ceiling_gb,
        )
    )

    candidate_budgets: list[tuple[str, int]] = [
        (f"kv-{int(round(frac * 100))}pct", max(1, int(round(baseline_bytes * frac))))
        for frac in budget_fractions
    ]
    if memory_ceiling_gb is not None:
        candidate_budgets.append(("kv-ceiling", max(1, int(round(memory_ceiling_gb * (1024**3))))))

    total_ret_weight = sum(0.4 + info.max_retrieval + 0.4 * info.max_sink_mass for info in infos)
    trials: list[OptimizationTrial] = []
    seen: set[int] = set()
    for label, budget_bytes in candidate_budgets:
        if budget_bytes in seen:
            continue
        seen.add(budget_bytes)
        plan = _solve_kv_budget(infos, layer_opts, budget_bytes)
        comp_bytes = sum(opt.bytes_at_ctx for opt in plan.values())
        comp_gb = comp_bytes / (1024**3)
        compression_ratio = baseline_bytes / max(1, comp_bytes)
        weighted_recall = sum(
            (0.4 + info.max_retrieval + 0.4 * info.max_sink_mass) * plan[info.layer_idx].recall_retained
            for info in infos
        ) / max(1e-9, total_ret_weight)
        min_layer_recall = min(opt.recall_retained for opt in plan.values())

        per_layer_cfg: dict[str, Any] = {}
        for info in infos:
            opt = plan[info.layer_idx]
            per_layer_cfg[str(info.layer_idx)] = {
                "bits": opt.bits,
                "protected_head_bits": 8 if (opt.bits < 8 and info.protected_head_frac > 0.0) else opt.bits,
                "protected_head_frac": round(info.protected_head_frac, 4),
                "sliding_window": opt.window,
                "sparse_topk": opt.topk_budget,
                "bytes_at_ctx": opt.bytes_at_ctx,
                "recall_retained": opt.recall_retained,
            }

        config: dict[str, Any] = {
            "budget_label": label,
            "target_ctx_tokens": target_ctx_tokens,
            "baseline_kv_gb": round(baseline_gb, 4),
            "compressed_kv_gb": round(comp_gb, 4),
            "synthesized_prior": synthesized_any,
            "layers": per_layer_cfg,
        }
        if evaluator is not None:
            metrics = dict(evaluator(config))
            metrics.setdefault("kv_memory_gb", round(comp_gb, 4))
            metrics.setdefault("compression_ratio", round(compression_ratio, 4))
            metrics.setdefault("kv_bytes_saved_gb", round(max(0.0, baseline_gb - comp_gb), 4))
            v_mode = "live_measured"
        else:
            metrics = {
                "kv_memory_gb": round(comp_gb, 4),
                "compression_ratio": round(compression_ratio, 4),
                "estimated_recall_proxy": round(weighted_recall, 4),
                "min_layer_recall_proxy": round(min_layer_recall, 4),
                "kv_bytes_saved_gb": round(max(0.0, baseline_gb - comp_gb), 4),
                "synthesized_prior": 1.0 if synthesized_any else 0.0,
                "proxy_mode": 1.0,
            }
            v_mode = "offline_analytical"
        accepted, reasons = active_gate.evaluate(metrics)
        trial = OptimizationTrial(
            pillar="kv",
            trial_id=label,
            config=config,
            accepted=accepted,
            verification_mode=v_mode,
            metrics={k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))},
            reason="; ".join(reasons),
        )
        trials.append(trial)
        if ledger is not None:
            ledger.record(trial)

    objectives = (
        {"kv_memory_gb": "min", "needle_recall": "max"}
        if any("needle_recall" in t.metrics for t in trials)
        else {"kv_memory_gb": "min", "estimated_recall_proxy": "max"}
    )
    pareto = non_dominated_frontier(trials, objectives, accepted_only=True)
    winner = select_winner(pareto, objectives)
    if winner is None:
        return ParetoFrontier(
            pillar="kv",
            trials=trials,
            winning_config={},
            winning_summary=f"kv: 0/{len(trials)} trials accepted under active gate",
        )
    rec_val = winner.metrics.get("needle_recall", winner.metrics.get("estimated_recall_proxy", 0.0))
    rec_lbl = "recall" if "needle_recall" in winner.metrics else "recall_proxy"
    summary = (
        f"kv: winner={winner.trial_id} {winner.metrics['compression_ratio']:.2f}x compression "
        f"({winner.metrics['kv_memory_gb']:.2f}GB/{baseline_gb:.2f}GB @ {target_ctx_tokens} ctx, "
        f"{rec_lbl}={rec_val:.3f})"
    )
    return ParetoFrontier(
        pillar="kv",
        trials=trials,
        winning_config=dict(winner.config),
        winning_summary=summary,
    )
