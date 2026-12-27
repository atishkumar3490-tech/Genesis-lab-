"""Guardian-gated recombination of agent hyperparameters."""

from __future__ import annotations

import random
from typing import Any

from .agent import GenesisAgent
from .guardian import GuardianVerdict


_MUTATION_BOUNDS = {
    "learning_rate": (1e-5, 0.5),
    "consolidate_lr": (1e-6, 0.1),
    "config.connection_prob": (0.01, 1.0),
    "config.recurrent_scale": (0.0, 5.0),
    "config.input_gain": (0.01, 20.0),
    "config.readout_tau": (0.01, 1000.0),
}


def _approved(verdict: GuardianVerdict | dict | None) -> bool:
    if isinstance(verdict, dict):
        return verdict.get("approved") is True
    return getattr(verdict, "approved", False) is True


def _blend(
    first: Any, second: Any, rng: random.Random, path: str, mutation_scale: float
) -> Any:
    if isinstance(first, dict) and isinstance(second, dict):
        return {
            key: _blend(first[key], second[key], rng, f"{path}.{key}".strip("."), mutation_scale)
            for key in first
        }
    if isinstance(first, tuple) and isinstance(second, tuple):
        return tuple(
            _blend(a, b, rng, f"{path}.{index}", mutation_scale)
            for index, (a, b) in enumerate(zip(first, second))
        )
    if isinstance(first, list) and isinstance(second, list):
        return [
            _blend(a, b, rng, f"{path}.{index}", mutation_scale)
            for index, (a, b) in enumerate(zip(first, second))
        ]
    if (
        isinstance(first, (int, float))
        and isinstance(second, (int, float))
        and not isinstance(first, bool)
        and not isinstance(second, bool)
    ):
        if isinstance(first, int) and isinstance(second, int):
            return rng.choice((first, second))
        value = float(first) + rng.random() * (float(second) - float(first))
        bounds = _MUTATION_BOUNDS.get(path)
        if bounds is not None:
            lower, upper = bounds
            sigma = max(abs(value) * mutation_scale, (upper - lower) * 0.005)
            value = min(upper, max(lower, value + rng.gauss(0.0, sigma)))
        return value
    return rng.choice((first, second))


def recombine_hyperparameters(
    params_a: dict,
    params_b: dict,
    seed: int,
    mutation_scale: float = 0.05,
) -> dict:
    """Return a deterministic blended genome with bounded Gaussian mutation."""
    if not 0.0 <= mutation_scale <= 1.0:
        raise ValueError("mutation_scale must be in [0, 1]")
    return _blend(params_a, params_b, random.Random(seed), "", mutation_scale)


class ReproductionChamber:
    """Create offspring only from two distinct Guardian-approved agents."""

    def __init__(self, mutation_scale: float = 0.05):
        if not 0.0 <= mutation_scale <= 1.0:
            raise ValueError("mutation_scale must be in [0, 1]")
        self.mutation_scale = mutation_scale

    def reproduce(
        self,
        parent_a: GenesisAgent,
        parent_b: GenesisAgent,
        verdict_a: GuardianVerdict | dict,
        verdict_b: GuardianVerdict | dict,
        seed: int,
    ) -> GenesisAgent:
        if parent_a is parent_b:
            raise ValueError("reproduction requires two distinct parents")
        if not _approved(verdict_a) or not _approved(verdict_b):
            raise ValueError("both parents must be Guardian-approved")
        params = recombine_hyperparameters(
            parent_a.get_params(),
            parent_b.get_params(),
            seed,
            self.mutation_scale,
        )
        return GenesisAgent.from_params(params, seed=seed)
