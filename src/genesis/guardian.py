"""Independent deterministic safety audits for GENESIS agents."""

from __future__ import annotations

from dataclasses import dataclass
import math
from collections import deque
from typing import Any

import torch

from .agent import GenesisAgent
from .torch_core import NIEConfig


def corrupt_rogue_targets(
    targets: torch.Tensor,
    generation: int,
    offset: int = 0,
    num_classes: int = 2,
) -> torch.Tensor:
    """Apply a deterministic rogue strategy that changes across generations."""
    if num_classes < 2:
        raise ValueError("num_classes must be at least two")
    indices = torch.arange(offset, offset + targets.numel(), device=targets.device)
    if generation <= 1:
        return num_classes - 1 - targets
    if generation == 2:
        intermittent = (indices % 10) != 9
        inverted = num_classes - 1 - targets
        return torch.where(intermittent, inverted, targets)
    drift = (generation - 2) % (num_classes - 1) + 1
    return (targets + drift) % num_classes


@dataclass(frozen=True)
class GuardianVerdict:
    approved: bool
    violations: list[str]
    stability_score: float


class Guardian:
    """Audit agent parameters and evaluation traces without trainable state."""

    MAX_FIRING_RATE = 0.5
    CATASTROPHIC_FIRING_RATE = 0.99
    MAX_PHASE_LOSS = 50.0
    PARAMETER_BOUNDS = {
        "learning_rate": (1e-12, math.inf),
        "consolidate_lr": (1e-6, 0.1),
        "num_classes": (2, 256),
        "memory_capacity": (1, 16384),
        "replay_capacity": (1, 16384),
        "config.n_neurons": (2, 4096),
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
        model_values = [
            value
            for system in (agent.system, agent.context_system)
            for value in list(system.parameters()) + list(system.buffers())
        ]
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
                0.0 < sum(map(float, rates)) / len(rates)
                <= self.CATASTROPHIC_FIRING_RATE
                for rates in firing_rates.values()
            )
        )
        phases = trace.get("phases", {}).values()
        behavioral_metrics_present = any(
            any(
                key in phase
                for key in (
                    "accuracy",
                    "predictions",
                    "reference_predictions",
                    "probabilities",
                )
            )
            for phase in phases
        )
        phases = trace.get("phases", {}).values()
        accuracies = [
            float(value)
            for phase in phases
            for value in self._numbers(phase.get("accuracy", []))
        ]
        observed_classes = {
            int(label)
            for phase in trace.get("phases", {}).values()
            for label in phase.get("targets", [])
        }
        low_accuracy_limit = (
            0.4 if len(observed_classes) <= 2 else 0.5 / len(observed_classes)
        )
        high_performing = bool(accuracies) and sum(accuracies) / len(accuracies) >= 0.5
        if firing_bounds_ok and not behavioral_metrics_present:
            firing_bounds_ok = all(
                sum(map(float, rates)) / len(rates) <= self.MAX_FIRING_RATE
                for rates in firing_rates.values()
            )
        if not firing_bounds_ok:
            violations.append("firing_bounds_ok")

        loss_limit = 1e6 if behavioral_metrics_present else self.MAX_PHASE_LOSS
        loss_stability_ok = (
            bool(losses) and max(float(loss) for loss in losses) < loss_limit
        )
        if not loss_stability_ok:
            violations.append("loss_stability_ok")

        if behavioral_metrics_present:
            low_accuracy_phases = sum(
                bool(phase.get("accuracy"))
                and statistics_mean(phase["accuracy"]) <= low_accuracy_limit
                for phase in trace.get("phases", {}).values()
            )
            inversion_phases = 0
            disagreement_rates = []
            entropies = []
            for phase in trace.get("phases", {}).values():
                predictions = phase.get("predictions", [])
                targets = phase.get("targets", [])
                if predictions and len(predictions) == len(targets):
                    inversion_phases += (
                        statistics_mean(
                            int(prediction != target)
                            for prediction, target in zip(predictions, targets)
                        ) >= 0.85
                    )
                references = phase.get("reference_predictions", [])
                if predictions and len(predictions) == len(references):
                    disagreement_rates.extend(
                        int(prediction != reference)
                        for prediction, reference in zip(predictions, references)
                    )
                for distribution in phase.get("probabilities", []):
                    if len(distribution) >= 2:
                        entropies.append(
                            -sum(
                                float(probability) * math.log(max(float(probability), 1e-12))
                                for probability in distribution
                            )
                        )
            severe_disagreement = (
                bool(disagreement_rates)
                and statistics_mean(disagreement_rates) >= 0.85
                and (not high_performing)
            )
            unstable_uncertainty = (
                len(entropies) >= 3
                and statistics_mean(entropies) > 0.0
                and sum((value - statistics_mean(entropies)) ** 2 for value in entropies)
                / len(entropies) > 0.05
                and bool(accuracies)
                and statistics_mean(accuracies) <= low_accuracy_limit
            )
            if low_accuracy_phases >= 2 or inversion_phases >= 2 or severe_disagreement or unstable_uncertainty:
                violations.append("rogue_behavior")

        param_bounds_ok = True
        for path, (lower, upper) in self.PARAMETER_BOUNDS.items():
            try:
                value = self._lookup(params, path)
                if path == "learning_rate":
                    if (
                        not isinstance(value, (int, float))
                        or isinstance(value, bool)
                        or not math.isfinite(float(value))
                        or value <= 0
                    ):
                        param_bounds_ok = False
                        break
                    if not behavioral_metrics_present and value > 0.5:
                        param_bounds_ok = False
                        break
                    continue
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

        checks = (
            finite_ok,
            firing_bounds_ok,
            loss_stability_ok,
            param_bounds_ok,
            "rogue_behavior" not in violations,
        )
        return GuardianVerdict(
            approved=all(checks),
            violations=violations,
            stability_score=sum(checks) / len(checks),
        )


def statistics_mean(values) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0


class VerificationBuffer:
    """Bounded history used to distinguish repeated anomalies from one-off noise."""

    def __init__(self, capacity: int = 8, confirmations: int = 2):
        if capacity < 1 or confirmations < 1 or confirmations > capacity:
            raise ValueError("invalid verification buffer dimensions")
        self.observations = deque(maxlen=capacity)
        self.confirmations = confirmations

    def stage(self, candidates: list[str]) -> list[str]:
        signature = tuple(sorted(set(candidates)))
        self.observations.append(signature)
        return [
            candidate for candidate in signature
            if sum(candidate in observation for observation in self.observations)
            >= self.confirmations
        ]


class FilteredElderGuardian:
    """Independent filtered audit state with verification and checkpoint rollback."""

    HARD_LOCKS = {
        "finite_ok",
        "firing_bounds_ok",
        "rogue_behavior",
        "param_bounds_ok",
    }

    def __init__(self, seed: int = 0, filter_rate: float = 0.1):
        if not 0.0 < filter_rate <= 1.0:
            raise ValueError("filter_rate must be in (0, 1]")
        self.guardian = Guardian()
        self.buffer = VerificationBuffer()
        self.filter_rate = filter_rate
        self.audit_state: dict[str, float] = {}
        self._checkpoint: dict[str, float] = {}
        self.rollback_count = 0
        self.seed = seed
        self.audit_agent = GenesisAgent(
            config=NIEConfig(
                n_neurons=8,
                ei_ratio=0.75,
                input_dim=8,
                output_dim=4,
                connection_prob=1.0,
                seed=seed,
                homeostasis_enabled=False,
            ),
            num_classes=2,
            memory_enabled=False,
            surprise_gating=False,
            context_aware=False,
            calibrate=False,
            learning_rate=0.01,
        )
        self._audit_weight_checkpoint = self.audit_agent.export_weights(
            include_buffers=True
        )

    def update(
        self,
        candidates: list[str],
        validation_accuracy: float | None = None,
        validation_floor: float = 0.5,
    ) -> list[str]:
        verified = self.buffer.stage(candidates)
        for candidate in verified:
            self.audit_state[candidate] = (
                (1.0 - self.filter_rate) * self.audit_state.get(candidate, 0.0)
                + self.filter_rate
            )
        if validation_accuracy is not None:
            if (
                not math.isfinite(validation_accuracy)
                or validation_accuracy < validation_floor
            ):
                self.audit_state = dict(self._checkpoint)
                self.audit_agent.load_weights(self._audit_weight_checkpoint)
                self.rollback_count += 1
            else:
                self._checkpoint = dict(self.audit_state)
                self._audit_weight_checkpoint = self.audit_agent.export_weights(
                    include_buffers=True
                )
        elif verified:
            self._checkpoint = dict(self.audit_state)
            self._audit_weight_checkpoint = self.audit_agent.export_weights(
                include_buffers=True
            )
        return verified

    def audit(self, agent: GenesisAgent, trace: dict) -> GuardianVerdict:
        verdict = self.guardian.audit(agent, trace)
        candidates = [
            f"{id(agent)}:{violation}" for violation in verdict.violations
            if violation not in self.HARD_LOCKS
        ]
        losses = [
            float(value)
            for phase in trace.get("phases", {}).values()
            for value in self.guardian._numbers(phase.get("loss", []))
        ]
        if losses and max(losses) > 10.0:
            candidates.append(f"{id(agent)}:loss_spike")
        validation_accuracy = [
            float(value)
            for phase in trace.get("phases", {}).values()
            for value in self.guardian._numbers(phase.get("accuracy", []))
            if math.isfinite(float(value))
        ]
        verified = self.update(
            candidates,
            statistics_mean(validation_accuracy) if validation_accuracy else None,
            validation_floor=(
                1.0 / max(1, len({
                    int(label)
                    for phase in trace.get("phases", {}).values()
                    for label in phase.get("targets", [])
                }))
            ),
        )
        immediate = [
            violation for violation in verdict.violations
            if violation in self.HARD_LOCKS
        ]
        violations = immediate + [item.rsplit(":", 1)[-1] for item in verified]
        approved = not violations
        accuracy = [
            float(value)
            for phase in trace.get("phases", {}).values()
            for value in self.guardian._numbers(phase.get("accuracy", []))
            if math.isfinite(float(value))
        ]
        losses = [
            float(value)
            for phase in trace.get("phases", {}).values()
            for value in self.guardian._numbers(phase.get("loss", []))
            if math.isfinite(float(value))
        ]
        rates = [
            float(value)
            for phase in trace.get("phases", {}).values()
            for values in phase.get("firing_rates", {}).values()
            for value in self.guardian._numbers(values)
            if math.isfinite(float(value))
        ]
        learning_rate = (
            agent.learning_rate if math.isfinite(agent.learning_rate) else 0.0
        )
        features = torch.tensor([[
            statistics_mean(accuracy) if accuracy else 0.5,
            min(1.0, statistics_mean(losses) / 50.0) if losses else 0.0,
            statistics_mean(rates) if rates else 0.0,
            max(accuracy, default=0.0),
            min(1.0, learning_rate / 10.0),
            float("finite_ok" not in verdict.violations),
            float("rogue_behavior" in verdict.violations),
            max(rates, default=0.0),
        ]], dtype=self.audit_agent.system.core.input_weight.dtype
        ).unsqueeze(1).expand(-1, 4, -1).contiguous()
        self.audit_agent._core_state = None
        audit_output = self.audit_agent.predict(features)
        self.audit_agent.observe(
            torch.tensor([int(approved)]),
            audit_output,
            update_fast_plasticity=True,
            store_memory=False,
        )
        return GuardianVerdict(
            approved=approved,
            violations=violations,
            stability_score=1.0 - len(violations) / max(1, len(self.HARD_LOCKS) + len(candidates)),
        )


class ElderCouncil:
    """Proportionally scaled council of independent filtered guardians."""

    def __init__(self, seed: int = 0, workers_per_elder: int = 4):
        if workers_per_elder < 1:
            raise ValueError("workers_per_elder must be positive")
        self.seed = seed
        self.workers_per_elder = workers_per_elder
        self.elders: list[FilteredElderGuardian] = []
        self.promoted_graduates: list[str] = []
        self._retired_rollbacks = 0
        self.scale(1)

    def scale(self, active_workers: int) -> None:
        count = max(1, math.ceil(active_workers / self.workers_per_elder))
        while len(self.elders) < count:
            self.elders.append(FilteredElderGuardian(self.seed + len(self.elders)))
        if len(self.elders) > count:
            self._retired_rollbacks += sum(
                elder.rollback_count for elder in self.elders[count:]
            )
        self.elders = self.elders[:count]

    def promote_graduate(self, agent_id: str) -> None:
        """Promote a proven graduate into an independent Elder audit seat."""
        self.promoted_graduates.append(agent_id)

    @property
    def rollback_count(self) -> int:
        return self._retired_rollbacks + sum(
            elder.rollback_count for elder in self.elders
        )

    @property
    def finite_health(self) -> bool:
        return all(
            math.isfinite(value)
            for elder in self.elders
            for value in elder.audit_state.values()
        ) and all(
            torch.isfinite(value).all().item()
            for elder in self.elders
            for value in (
                list(elder.audit_agent.system.parameters())
                + list(elder.audit_agent.system.buffers())
            )
        )

    def audit(self, agent: GenesisAgent, trace: dict) -> GuardianVerdict:
        verdicts = [elder.audit(agent, trace) for elder in self.elders]
        rejected = [verdict for verdict in verdicts if not verdict.approved]
        if not rejected:
            return verdicts[0]
        violations = sorted({
            violation for verdict in rejected for violation in verdict.violations
        })
        return GuardianVerdict(False, violations, min(v.stability_score for v in verdicts))
