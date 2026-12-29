# SPDX-License-Identifier: Apache-2.0
"""Append-only JSONL Pareto ledger with strict dominance and frontier selection."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Literal

from modelforge.schema import OptimizationTrial, ParetoFrontier

ObjectiveDirection = Literal["min", "max"]


def _is_better(a: float, b: float, direction: ObjectiveDirection) -> bool:
    if direction == "min":
        return a < b
    return a > b


def _is_at_least_as_good(a: float, b: float, direction: ObjectiveDirection) -> bool:
    if direction == "min":
        return a <= b
    return a >= b


def dominates(
    a_metrics: Mapping[str, float],
    b_metrics: Mapping[str, float],
    objectives: Mapping[str, ObjectiveDirection],
) -> bool:
    """Return True iff ``a_metrics`` strictly Pareto-dominates ``b_metrics``."""
    if not objectives:
        raise ValueError("objectives must be non-empty")
    strictly_better = False
    for key, direction in objectives.items():
        if key not in a_metrics or key not in b_metrics:
            return False
        a_val = float(a_metrics[key])
        b_val = float(b_metrics[key])
        if not (math.isfinite(a_val) and math.isfinite(b_val)):
            return False
        if not _is_at_least_as_good(a_val, b_val, direction):
            return False
        if _is_better(a_val, b_val, direction):
            strictly_better = True
    return strictly_better


def non_dominated_frontier(
    trials: Sequence[OptimizationTrial],
    objectives: Mapping[str, ObjectiveDirection],
    *,
    accepted_only: bool = True,
) -> list[OptimizationTrial]:
    """Return the exact non-dominated Pareto subset from ``trials``."""
    pool = [t for t in trials if (t.accepted or not accepted_only)]
    frontier: list[OptimizationTrial] = []
    for idx, candidate in enumerate(pool):
        if any(
            other_idx != idx and dominates(other.metrics, candidate.metrics, objectives)
            for other_idx, other in enumerate(pool)
        ):
            continue
        frontier.append(candidate)
    return frontier


def select_winner(
    frontier: Sequence[OptimizationTrial],
    objectives: Mapping[str, ObjectiveDirection],
    *,
    primary_key: str | None = None,
) -> OptimizationTrial | None:
    """Select the winning trial from a Pareto frontier.

    When ``primary_key`` is given, picks the extreme point along that objective.
    Otherwise picks the knee point minimizing normalized L2 distance to the ideal point.
    """
    if not frontier:
        return None
    if len(frontier) == 1:
        return frontier[0]
    if primary_key is not None and primary_key in objectives:
        direction = objectives[primary_key]
        valid = [t for t in frontier if primary_key in t.metrics and math.isfinite(t.metrics[primary_key])]
        if valid:
            return (
                min(valid, key=lambda t: t.metrics[primary_key])
                if direction == "min"
                else max(valid, key=lambda t: t.metrics[primary_key])
            )

    keys = [k for k in objectives if all(k in t.metrics and math.isfinite(t.metrics[k]) for t in frontier)]
    if not keys:
        return frontier[0]
    mins = {k: min(t.metrics[k] for t in frontier) for k in keys}
    maxs = {k: max(t.metrics[k] for t in frontier) for k in keys}

    def _ideal_dist(trial: OptimizationTrial) -> float:
        sq = 0.0
        for k in keys:
            span = maxs[k] - mins[k]
            if span <= 1e-12:
                continue
            val = trial.metrics[k]
            dist = (val - mins[k]) / span if objectives[k] == "min" else (maxs[k] - val) / span
            sq += dist * dist
        return math.sqrt(sq)

    return min(frontier, key=_ideal_dist)


class ParetoLedger:
    """Append-only JSONL ledger recording every accepted and rejected optimization trial."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def record(self, trial: OptimizationTrial) -> OptimizationTrial:
        """Append a single validated ``OptimizationTrial`` to the JSONL ledger."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(trial.model_dump(mode="json"), sort_keys=True, ensure_ascii=False)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
            fh.flush()
        return trial

    def record_many(self, trials: Sequence[OptimizationTrial]) -> None:
        """Append multiple trials atomically in sequence."""
        if not trials:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            for trial in trials:
                line = json.dumps(trial.model_dump(mode="json"), sort_keys=True, ensure_ascii=False)
                fh.write(line + "\n")
            fh.flush()

    def load_all(
        self,
        *,
        pillar: str | None = None,
        accepted_only: bool = False,
    ) -> list[OptimizationTrial]:
        """Read all trials from disk with optional pillar and acceptance filters."""
        if not self.path.exists():
            return []
        trials: list[OptimizationTrial] = []
        with self.path.open("r", encoding="utf-8") as fh:
            for raw_line in fh:
                stripped = raw_line.strip()
                if not stripped:
                    continue
                trial = OptimizationTrial.model_validate_json(stripped)
                if pillar is not None and trial.pillar != pillar:
                    continue
                if accepted_only and not trial.accepted:
                    continue
                trials.append(trial)
        return trials

    def rejected_trials(self, *, pillar: str | None = None) -> list[OptimizationTrial]:
        """Return every rejected trial recorded in the ledger."""
        return [t for t in self.load_all(pillar=pillar, accepted_only=False) if not t.accepted]

    def build_frontier(
        self,
        pillar: str,
        objectives: Mapping[str, ObjectiveDirection],
        *,
        primary_key: str | None = None,
    ) -> ParetoFrontier:
        """Build a ``ParetoFrontier`` from all recorded trials for ``pillar``."""
        all_trials = self.load_all(pillar=pillar, accepted_only=False)
        pareto = non_dominated_frontier(all_trials, objectives, accepted_only=True)
        winner = select_winner(pareto, objectives, primary_key=primary_key)
        if winner is None:
            summary = f"{pillar}: 0/{len(all_trials)} trials accepted"
            return ParetoFrontier(
                pillar=pillar,
                trials=all_trials,
                winning_config={},
                winning_summary=summary,
            )
        metrics_str = ", ".join(f"{k}={winner.metrics[k]:.4g}" for k in objectives if k in winner.metrics)
        summary = (
            f"{pillar}: winner={winner.trial_id} ({len(pareto)} non-dominated of "
            f"{sum(t.accepted for t in all_trials)}/{len(all_trials)} accepted; {metrics_str})"
        )
        return ParetoFrontier(
            pillar=pillar,
            trials=all_trials,
            winning_config=dict(winner.config),
            winning_summary=summary,
        )
