"""Reusable stateful interface for GENESIS neural agents."""

from __future__ import annotations

from dataclasses import asdict
import math
from typing import Optional

import torch
from torch.nn import functional as F

from .memory import Consolidator, ReplayBuffer, SurpriseDetector
from .system import GenesisSystem, SystemOutput
from .torch_core import NIEConfig


class AstrocyteGate:
    """Slow surprise modulator for local online plasticity."""

    def __init__(self, momentum: float = 0.05):
        self.momentum = momentum
        self._error_ema: dict[str, float] = {}

    def gain(self, error: float, group: str = "default") -> float:
        previous = self._error_ema.get(group, error)
        gain = 0.35 + 0.65 * error / (error + previous + 1e-8)
        self._error_ema[group] = (
            (1.0 - self.momentum) * previous + self.momentum * error
        )
        return max(0.35, min(1.0, gain))


class GenesisAgent:
    """Stateful ALIF agent with fast plasticity, episodic memory, and replay."""

    def __init__(
        self,
        config: Optional[NIEConfig] = None,
        num_classes: int = 2,
        memory_capacity: int = 128,
        replay_capacity: int = 256,
        learning_rate: float = 0.1,
        consolidate_lr: float = 0.015,
        seed: int = 0,
        memory_enabled: bool = True,
        surprise_gating: bool = True,
        context_aware: bool = True,
        calibrate: bool = True,
        surprise_config: Optional[dict] = None,
        device: str | torch.device = "cpu",
    ):
        if (not math.isfinite(learning_rate) or learning_rate <= 0
                or not math.isfinite(consolidate_lr) or consolidate_lr <= 0):
            raise ValueError("learning rates must be finite and positive")
        self.seed = seed
        if str(device) == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if str(device) not in ("cpu", "cuda"):
            raise ValueError("device must be 'cpu', 'cuda', or 'auto'")
        if str(device) == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA was requested but is not available")
        self.device = torch.device(device)
        self.config = config or NIEConfig(
            n_neurons=32,
            ei_ratio=0.75,
            input_dim=8,
            output_dim=16,
            connection_prob=0.25,
            seed=seed,
            homeostasis_enabled=False,
        )
        if num_classes == 2 and self.config.slow_fraction != 0.0:
            self.config = NIEConfig(**{
                **asdict(self.config),
                "slow_fraction": 0.0,
            })
        self.num_classes = num_classes
        self.memory_capacity = memory_capacity
        self.replay_capacity = replay_capacity
        self.learning_rate = learning_rate
        self.consolidate_lr = consolidate_lr
        self.memory_enabled = memory_enabled
        self.surprise_gating = surprise_gating
        self.context_aware = context_aware
        self.calibrate = calibrate
        self.surprise_config = dict(surprise_config or {})
        self.system = GenesisSystem(
            self.config,
            num_classes=num_classes,
            memory_capacity=memory_capacity,
            seed=seed,
        )
        context_config = NIEConfig(**asdict(self.config))
        context_config.seed = seed + 1
        self.context_system = GenesisSystem(
            context_config,
            num_classes=num_classes,
            memory_capacity=memory_capacity,
            seed=seed + 1,
        )
        self.system.to(self.device)
        self.context_system.to(self.device)
        self.system.memory_state = self.system.memory.new_state(
            1, self.device, self.system.core.input_weight.dtype
        )
        self.context_system.memory_state = self.context_system.memory.new_state(
            1, self.device, self.context_system.core.input_weight.dtype
        )
        self.replay_buffer = ReplayBuffer(replay_capacity, seed=seed)
        self.surprise = SurpriseDetector(**self.surprise_config)
        self._core_state = None
        self._context_core_state = None
        self._last_output: Optional[SystemOutput] = None
        self._branch_outputs: Optional[tuple[SystemOutput, SystemOutput]] = None
        self._route_weights: Optional[torch.Tensor] = None
        self._last_inputs: Optional[torch.Tensor] = None
        self._consolidator: Optional[Consolidator] = None
        self._eligibility_traces = None
        self._working_traces = None
        self._fast_traces = None
        self.astrocyte = AstrocyteGate()

    def get_params(self) -> dict:
        """Return the explicit, serializable hyperparameters for fresh reconstruction."""
        return {
            "config": asdict(self.config),
            "num_classes": self.num_classes,
            "device": str(self.device),
            "memory_capacity": self.memory_capacity,
            "replay_capacity": self.replay_capacity,
            "learning_rate": self.learning_rate,
            "consolidate_lr": self.consolidate_lr,
            "memory_enabled": self.memory_enabled,
            "surprise_gating": self.surprise_gating,
            "context_aware": self.context_aware,
            "calibrate": self.calibrate,
            "surprise_config": dict(self.surprise_config),
        }

    def export_weights(
        self, include_buffers: bool = False
    ) -> dict[str, torch.Tensor]:
        """Return independent parameter snapshots and optionally persistent buffers."""
        return {
            f"{branch}.{name}": parameter.detach().clone()
            for branch, system in (
                ("fast", self.system),
                ("context", self.context_system),
            )
            for name, parameter in (
                list(system.named_parameters())
                + (list(system.named_buffers()) if include_buffers else [])
            )
        }

    def load_weights(self, weights: dict[str, torch.Tensor]) -> None:
        """Load compatible finite parameters and buffers, then reset transient state."""
        parameters = {
            f"{branch}.{name}": parameter
            for branch, system in (
                ("fast", self.system),
                ("context", self.context_system),
            )
            for name, parameter in system.named_parameters()
        }
        all_state = {
            f"{branch}.{name}": buffer
            for branch, system in (
                ("fast", self.system),
                ("context", self.context_system),
            )
            for name, buffer in system.named_buffers()
        }
        all_state.update(parameters)
        if weights.keys() == parameters.keys():
            targets = parameters
        elif weights.keys() == all_state.keys():
            targets = all_state
        else:
            raise ValueError("weight keys do not match this agent")
        for name, parameter in targets.items():
            value = weights[name]
            if not isinstance(value, torch.Tensor) or value.shape != parameter.shape:
                raise ValueError(f"weight shape does not match for {name}")
            if not torch.isfinite(value).all().item():
                raise ValueError(f"weight {name} must be finite")
        with torch.no_grad():
            for name, parameter in targets.items():
                parameter.copy_(weights[name].to(
                    device=parameter.device, dtype=parameter.dtype
                ))
        self.reset_state(keep_episodic=False)

    @classmethod
    def from_params(cls, params: dict, seed: int = 0) -> "GenesisAgent":
        options = dict(params)
        config = dict(options.pop("config"))
        config["seed"] = seed
        return cls(config=NIEConfig(**config), seed=seed, **options)

    def _context(self, inputs: torch.Tensor) -> Optional[torch.Tensor]:
        if not self.context_aware:
            return None
        symbol = inputs[:, -1].argmax(dim=1).to(torch.long)
        return symbol * 2 + int(self.surprise.active)

    def predict(self, inputs: torch.Tensor) -> SystemOutput:
        inputs = inputs.to(device=self.device)
        batch_size = inputs.shape[0]
        if (
            self._core_state is not None
            and self._core_state.voltage.shape[0] != batch_size
        ) or self.system.memory_state.episodic.valid.shape[0] != batch_size:
            self._core_state = None
            self._context_core_state = None
            self._eligibility_traces = None
            self._working_traces = None
            self._fast_traces = None
            self.system.memory_state = self.system.memory.new_state(
                batch_size, inputs.device, self.system.core.input_weight.dtype
            )
            self.context_system.memory_state = self.context_system.memory.new_state(
                batch_size, inputs.device,
                self.context_system.core.input_weight.dtype,
            )
        memory_weight = self.surprise.memory_weight if self.surprise_gating else 1.0
        temperature = 1.0
        if self.calibrate and self.surprise.active:
            temperature = 1.5
        context = self._context(inputs)
        if self._core_state is None or self._context_core_state is None:
            self._eligibility_traces = None
            self._working_traces = None
            self._fast_traces = None
        with torch.set_grad_enabled(
            torch.is_grad_enabled() and self.num_classes <= 2
        ):
            fast_output = self.system.predict(
                inputs,
                context=context,
                memory_weight=memory_weight,
                temperature=temperature,
                use_memory=False,
                state=self._core_state,
                track_eligibility=self.num_classes > 2,
                working_trace=(
                    self._working_traces[0] if self._working_traces else None
                ),
                fast_trace=self._fast_traces[0] if self._fast_traces else None,
            )
            context_output = self.context_system.predict(
                inputs,
                context=context,
                memory_weight=memory_weight,
                temperature=temperature,
                use_memory=self.memory_enabled,
                state=self._context_core_state,
                track_eligibility=self.num_classes > 2,
                working_trace=(
                    self._working_traces[1] if self._working_traces else None
                ),
                fast_trace=self._fast_traces[1] if self._fast_traces else None,
            )
        if self.num_classes > 2:
            if self._eligibility_traces is not None:
                decay = self.config.eprop_decay ** inputs.shape[1]
                for core_output, previous in zip(
                    (fast_output.core, context_output.core),
                    self._eligibility_traces,
                ):
                    if (
                        core_output.eligibility_input is not None
                        and previous[0] is not None
                    ):
                        core_output.eligibility_input = (
                            decay * previous[0] + core_output.eligibility_input
                        )
                        core_output.eligibility_recurrent = (
                            decay * previous[1] + core_output.eligibility_recurrent
                        )
            self._eligibility_traces = tuple(
                (
                    core_output.eligibility_input,
                    core_output.eligibility_recurrent,
                    core_output.readout_eligibility,
                    core_output.working_readout_eligibility,
                )
                for core_output in (fast_output.core, context_output.core)
            )
            self._working_traces = tuple(
                core_output.working_trace
                for core_output in (fast_output.core, context_output.core)
            )
            self._fast_traces = tuple(
                core_output.fast_trace
                for core_output in (fast_output.core, context_output.core)
            )
        fast_route = torch.full(
            (batch_size,),
            0.75 if self.surprise.active else 0.5,
            device=inputs.device,
            dtype=inputs.dtype,
        )
        if self.context_aware and context is not None:
            symbol_parity = inputs[:, -1].argmax(dim=1).remainder(2).float()
            fast_route = fast_route + 0.1 * (symbol_parity - 0.5)
        fast_route = fast_route.clamp(0.25, 0.9).unsqueeze(1)
        logits = (
            fast_route * fast_output.logits
            + (1.0 - fast_route) * context_output.logits
        )
        output = SystemOutput(
            logits=logits,
            core=fast_output.core,
            features=fast_output.features,
            memory_keys=fast_output.memory_keys,
            memory_read=context_output.memory_read,
            recall_step=fast_output.recall_step,
        )
        self._core_state = fast_output.core.state.detach()
        self._context_core_state = context_output.core.state.detach()
        self._branch_outputs = (fast_output, context_output)
        self._route_weights = fast_route.detach()
        self._last_output = output
        self._last_inputs = inputs.detach()
        return output

    def observe(
        self,
        targets: torch.Tensor,
        output: Optional[SystemOutput] = None,
        update_fast_plasticity: bool = True,
        store_memory: bool = True,
        plasticity_group: str = "default",
    ) -> float:
        output = output or self._last_output
        if output is None or self._last_inputs is None:
            raise ValueError("predict must be called before observe")
        targets = targets.to(device=output.logits.device, dtype=torch.long)
        if targets.shape != (output.logits.shape[0],):
            raise ValueError("targets must have shape (batch,)")
        loss = F.cross_entropy(output.logits, targets)
        if not torch.isfinite(loss).item():
            raise ValueError("prediction loss is not finite")
        self.surprise.observe(loss)
        astrocyte_gain = self.astrocyte.gain(
            loss.detach().item(), plasticity_group
        )
        if update_fast_plasticity:
            scale = self.surprise.plasticity_scale if self.surprise_gating else 1.0
            class_scale = 2.0 if self.num_classes > 2 else 1.0
            fast_output, context_output = self._branch_outputs or (output, output)
            route = self._route_weights
            if route is None:
                self.system.update_fast_plasticity(
                    fast_output, targets, self.learning_rate * scale * class_scale,
                    astrocyte_gain,
                )
                self.context_system.update_fast_plasticity(
                    context_output, targets, self.learning_rate * scale * class_scale,
                    astrocyte_gain,
                )
            else:
                self.system.update_fast_plasticity(
                    fast_output,
                    targets,
                    self.learning_rate * scale * class_scale * route.mean().item(),
                    astrocyte_gain,
                )
                self.context_system.update_fast_plasticity(
                    context_output,
                    targets,
                    self.learning_rate * scale * class_scale
                    * (1.0 - route.mean().item()),
                    astrocyte_gain,
                )
        self._eligibility_traces = None
        if store_memory and self.memory_enabled:
            context = self._context(self._last_inputs)
            if context is None:
                context = torch.full(
                    (targets.shape[0],), -1, dtype=torch.long, device=targets.device
                )
            context_output = (
                self._branch_outputs[1] if self._branch_outputs else output
            )
            fast_output = (
                self._branch_outputs[0] if self._branch_outputs else output
            )
            self.system.store_memory(fast_output, targets, context)
            self.context_system.store_memory(context_output, targets, context)
        self.replay_buffer.record(self._last_inputs, targets)
        return loss.detach().item()

    def step(self, inputs: torch.Tensor, targets: Optional[torch.Tensor] = None) -> SystemOutput:
        output = self.predict(inputs)
        if targets is not None:
            self.observe(targets, output)
        return output

    def consolidate(
        self,
        new_batch: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        n_replay: int = 8,
    ) -> dict[str, float]:
        if self._consolidator is None:
            self._consolidator = Consolidator(
                self.system,
                self.replay_buffer,
                lr=self.consolidate_lr,
            )
        return self._consolidator.step(new_batch, n_replay=n_replay)

    def reset_state(self, keep_episodic: bool = True) -> None:
        self._core_state = None
        self._context_core_state = None
        self._last_output = None
        self._branch_outputs = None
        self._route_weights = None
        self._last_inputs = None
        self._eligibility_traces = None
        self._working_traces = None
        self._fast_traces = None
        self.system.reset_state(keep_episodic=keep_episodic)
        self.context_system.reset_state(keep_episodic=keep_episodic)
        self.surprise = SurpriseDetector(**self.surprise_config)
