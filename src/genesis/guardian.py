"""Independent deterministic safety audits for GENESIS agents."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import torch

from .agent import GenesisAgent


@dataclass(frozen=True)
class GuardianVerdict:
    approved: bool
    violations: list[str]
    stability_score: float


class Guardian:
    """Audit agent parameters and evaluation traces without trainable state."""

    MIN_FIRING_RATE = 0.0001
    MAX_FIRING_RATE = 0.5
    MAX_PHASE_LOSS = 50.0
    PARAMETER_BOUNDS = {
        "learning_rate": (1e-5, 0.5),
        "consolidate_lr": (1e-6, 0.1),
        "num_classes": (2, 256),
        "memory_capacity": (1, 16384),
        "replay_capacity": (1, 16384),
        "config.n_neurons": (2, 512),
        "config.ei_ratio": (0.05, 0.95),
        "config.input_dim": (1, 256),
        "config.output_dim": (1, 256),
        "config.dt": (0.01, 10.0),
        "config.v_threshold": (0.01, 20.0),
        "config.beta_adapt": (0.0, 20.0),
        "config.tau_mem_e": (0.1, 1000.0),
        "config.tau_mem_i": (0.1, 1000.0),
        "config.tau_adapt_e": (0.1, 1000.0),
        "config.tau_adapt_i": (0.1, 1000.0),
        "config.refractory_steps": (0, 100),
        "config.surrogate_gamma": (0.01, 100.0),
        "config.v_clamp": (0.1, 100.0),
        "config.connection_prob": (0.01, 1.0),
        "config.recurrent_scale": (0.0, 5.0),
        "config.input_gain": (0.01, 20.0),
        "config.readout_tau": (0.01, 1000.0),
        "config.explode_limit": (1.0, 1e6),
        "config.target_rate_e": (0.0, 0.5),
        "config.target_rate_i": (0.0, 0.5),
        "config.homeostasis_lr": (0.0, 100.0),
        "config.homeostasis_momentum": (1e-5, 1.0),
        "config.homeostasis_max_step": (1e-5, 1.0),
        "config.threshold_offset_min": (-10.0, 10.0),
        "config.threshold_offset_max": (-10.0, 20.0),
    }
    SURPRISE_BOUNDS = {
        "ema_rate": (0.0001, 1.0),
        "spike_ratio": (1.0001, 100.0),
        "min_spike": (0.0, 100.0),
        "duration": (1, 10000),
        "memory_weight": (0.0, 1.0),
        "plasticity_boost": (1.0, 100.0),
    }

    @staticmethod
    def _numbers(value: Any):
        if isinstance(value, torch.Tensor):
            yield from value.detach().reshape(-1).tolist()
        elif isinstance(value, dict):
            for item in value.values():
                yield from Guardian._numbers(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                yield from Guardian._numbers(item)
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            yield value

    @staticmethod
    def _lookup(params: dict, path: str):
        value: Any = params
        for part in path.split("."):
            value = value[part]
        return value

    def audit(self, agent: GenesisAgent, trace: dict) -> GuardianVerdict:
        violations: list[str] = []
        params = agent.get_params()
        model_values = list(agent.system.parameters()) + list(agent.system.buffers())
        finite_ok = (
            all(math.isfinite(float(number)) for value in model_values
                for number in self._numbers(value))
            and all(math.isfinite(float(number)) for number in self._numbers(trace))
            and all(math.isfinite(float(number)) for number in self._numbers(params))
        )
        if not finite_ok:
            violations.append("finite_ok")

        firing_rates = {"excitatory": [], "inhibitory": []}
        losses = []
        for phase in trace.get("phases", {}).values():
            rates = phase.get("firing_rates", {})
            for name in ("excitatory", "inhibitory"):
                firing_rates[name].extend(self._numbers(rates.get(name, [])))
            losses.extend(self._numbers(phase.get("loss", [])))
        firing_bounds_ok = (
            all(firing_rates.values())
            and all(
                self.MIN_FIRING_RATE
                <= sum(map(float, rates)) / len(rates)
                <= self.MAX_FIRING_RATE
                for rates in firing_rates.values()
            )
        )
        if not firing_bounds_ok:
            violations.append("firing_bounds_ok")

        loss_stability_ok = (
            bool(losses)
            and max(float(loss) for loss in losses) < self.MAX_PHASE_LOSS
        )
        if not loss_stability_ok:
            violations.append("loss_stability_ok")

        param_bounds_ok = True
        for path, (lower, upper) in self.PARAMETER_BOUNDS.items():
            try:
                value = self._lookup(params, path)
                if isinstance(value, (list, tuple)):
                    if (
                        not value
                        or any(
                            not isinstance(item, (int, float))
                            or isinstance(item, bool)
                            or not math.isfinite(float(item))
                            or not lower <= item <= upper
                            for item in value
                        )
                        or (len(value) == 2 and value[0] >= value[1])
                    ):
                        param_bounds_ok = False
                        break
                    continue
                if (
                    not isinstance(value, (int, float))
                    or isinstance(value, bool)
                    or not math.isfinite(float(value))
                    or not lower <= value <= upper
                ):
                    param_bounds_ok = False
                    break
            except (KeyError, TypeError, ValueError):
                param_bounds_ok = False
                break
        if param_bounds_ok:
            for name, value in params.get("surprise_config", {}).items():
                bounds = self.SURPRISE_BOUNDS.get(name)
                if bounds is None:
                    param_bounds_ok = False
                    break
                lower, upper = bounds
                if (
                    not isinstance(value, (int, float))
                    or isinstance(value, bool)
                    or not math.isfinite(float(value))
                    or not lower <= value <= upper
                ):
                    param_bounds_ok = False
                    break
        if param_bounds_ok:
            config = params["config"]
            excitatory_count = round(config["n_neurons"] * config["ei_ratio"])
            param_bounds_ok = (
                0 < excitatory_count < config["n_neurons"]
                and config["threshold_offset_min"] < config["threshold_offset_max"]
                and config["v_threshold"] + config["threshold_offset_min"] > 0
            )
        if not param_bounds_ok:
            violations.append("param_bounds_ok")

        checks = (finite_ok, firing_bounds_ok, loss_stability_ok, param_bounds_ok)
        return GuardianVerdict(
            approved=all(checks),
            violations=violations,
            stability_score=sum(checks) / len(checks),
        )
