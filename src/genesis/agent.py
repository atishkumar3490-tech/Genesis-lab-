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
    ):
        if (not math.isfinite(learning_rate) or learning_rate <= 0
                or not math.isfinite(consolidate_lr) or consolidate_lr <= 0):
            raise ValueError("learning rates must be finite and positive")
        self.seed = seed
        self.config = config or NIEConfig(
            n_neurons=32,
            ei_ratio=0.75,
            input_dim=8,
            output_dim=16,
            connection_prob=0.25,
            seed=seed,
            homeostasis_enabled=False,
        )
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
        self.replay_buffer = ReplayBuffer(replay_capacity, seed=seed)
        self.surprise = SurpriseDetector(**self.surprise_config)
        self._core_state = None
        self._last_output: Optional[SystemOutput] = None
        self._last_inputs: Optional[torch.Tensor] = None
        self._consolidator: Optional[Consolidator] = None

    def get_params(self) -> dict:
        """Return the explicit, serializable hyperparameters for fresh reconstruction."""
        return {
            "config": asdict(self.config),
            "num_classes": self.num_classes,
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

    def export_weights(self) -> dict[str, torch.Tensor]:
        """Return an independent snapshot of all trainable spiking-system weights."""
        return {
            name: parameter.detach().clone()
            for name, parameter in self.system.named_parameters()
        }

    def load_weights(self, weights: dict[str, torch.Tensor]) -> None:
        """Load a compatible finite weight snapshot and reset transient state."""
        parameters = dict(self.system.named_parameters())
        if weights.keys() != parameters.keys():
            raise ValueError("weight keys do not match this agent")
        for name, parameter in parameters.items():
            value = weights[name]
            if not isinstance(value, torch.Tensor) or value.shape != parameter.shape:
                raise ValueError(f"weight shape does not match for {name}")
            if not torch.isfinite(value).all().item():
                raise ValueError(f"weight {name} must be finite")
        with torch.no_grad():
            for name, parameter in parameters.items():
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
        batch_size = inputs.shape[0]
        if (
            self._core_state is not None
            and self._core_state.voltage.shape[0] != batch_size
        ) or self.system.memory_state.episodic.valid.shape[0] != batch_size:
            self._core_state = None
            self.system.memory_state = self.system.memory.new_state(
                batch_size, inputs.device, self.system.core.input_weight.dtype
            )
        memory_weight = self.surprise.memory_weight if self.surprise_gating else 1.0
        temperature = 1.0
        if self.calibrate and self.surprise.active:
            temperature = 1.5
        output = self.system.predict(
            inputs,
            context=self._context(inputs),
            memory_weight=memory_weight,
            temperature=temperature,
            use_memory=self.memory_enabled,
            state=self._core_state,
        )
        self._core_state = output.core.state.detach()
        self._last_output = output
        self._last_inputs = inputs.detach()
        return output

    def observe(
        self,
        targets: torch.Tensor,
        output: Optional[SystemOutput] = None,
        update_fast_plasticity: bool = True,
        store_memory: bool = True,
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
        if update_fast_plasticity:
            scale = self.surprise.plasticity_scale if self.surprise_gating else 1.0
            self.system.update_fast_plasticity(
                output, targets, self.learning_rate * scale
            )
        if store_memory and self.memory_enabled:
            context = self._context(self._last_inputs)
            if context is None:
                context = torch.full(
                    (targets.shape[0],), -1, dtype=torch.long, device=targets.device
                )
            self.system.store_memory(output, targets, context)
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
        self._last_output = None
        self._last_inputs = None
        self.system.reset_state(keep_episodic=keep_episodic)
        self.surprise = SurpriseDetector(**self.surprise_config)
