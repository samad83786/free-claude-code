"""Iterative knowledge training loop primitives.

This module does not train a full LLM itself. Instead, it provides a deterministic,
testable control loop for repeatedly improving a model with additional data slices
until quality targets are met or a hard budget is reached.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class IterationResult:
    """Result for a single train/evaluate cycle."""

    iteration: int
    information_units: int
    score: float
    passed: bool


@dataclass(frozen=True)
class LoopConfig:
    """Configuration for the iterative improvement process."""

    target_score: float
    max_iterations: int
    base_information_units: int = 100
    increment_per_iteration: int = 50

    def validate(self) -> None:
        if not 0.0 < self.target_score <= 1.0:
            msg = "target_score must be in (0.0, 1.0]"
            raise ValueError(msg)
        if self.max_iterations < 1:
            msg = "max_iterations must be >= 1"
            raise ValueError(msg)
        if self.base_information_units < 1:
            msg = "base_information_units must be >= 1"
            raise ValueError(msg)
        if self.increment_per_iteration < 1:
            msg = "increment_per_iteration must be >= 1"
            raise ValueError(msg)


ScoreFunction = Callable[[int], float]


def default_score_function(information_units: int) -> float:
    """Monotonic saturating curve used for baseline simulations.

    The curve is bounded by 1.0 and increases with additional information.
    """

    return information_units / (information_units + 500.0)


def run_iterative_training_loop(
    config: LoopConfig,
    score_function: ScoreFunction = default_score_function,
) -> list[IterationResult]:
    """Run train/evaluate iterations until target quality or max budget is reached.

    This operationalizes: "train, evaluate, add more information if not good enough".
    """

    config.validate()

    results: list[IterationResult] = []

    for iteration in range(1, config.max_iterations + 1):
        information_units = (
            config.base_information_units
            + (iteration - 1) * config.increment_per_iteration
        )
        raw_score = score_function(information_units)
        score = max(0.0, min(raw_score, 1.0))
        passed = score >= config.target_score

        results.append(
            IterationResult(
                iteration=iteration,
                information_units=information_units,
                score=score,
                passed=passed,
            )
        )

        if passed:
            break

    return results


def summarize_outcome(results: list[IterationResult]) -> str:
    """Return a human-readable status summary."""

    if not results:
        return "No iterations were run."

    last = results[-1]
    if last.passed:
        return (
            "Target reached at iteration "
            f"{last.iteration} with score {last.score:.3f} using "
            f"{last.information_units} information units."
        )

    return (
        "Target not reached after "
        f"{last.iteration} iterations. Best score {last.score:.3f} with "
        f"{last.information_units} information units."
    )
