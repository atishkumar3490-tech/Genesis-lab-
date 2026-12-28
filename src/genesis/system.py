"""Compositions of the GENESIS neural core and explicit memory state."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch
from torch import nn

from .memory import EpisodicRead, MemorySubsystem
from .torch_core import CoreOutput, NIEConfig, NIECore


@dataclass
class SystemOutput:
    logits: torch.Tensor
    core: CoreOutput
    features: torch.Tensor
    memory_keys: torch.Tensor
    memory_read: EpisodicRead
    recall_step: Optional[torch.Tensor] = None


class GenesisSystem(nn.Module):
    """ALIF core with a classifier, fast weights, and target-valued episodic memory."""

    def __init__(
        self,
        config: Optional[NIEConfig] = None,
        num_classes: int = 2,
        memory_capacity: int = 128,
        seed: int = 0,
    ):
        super().__init__()
        if num_classes < 2 or memory_capacity < 1:
            raise ValueError("num_classes must be >= 2 and memory_capacity >= 1")
        self.cfg = config or NIEConfig(seed=seed, homeostasis_enabled=False)
        torch.manual_seed(seed)
        self.core = NIECore(self.cfg)
        self.classifier = nn.Linear(self.cfg.output_dim, num_classes)
        self.classifier.to(dtype=self.core.input_weight.dtype)
        self.working_classifier = nn.Parameter(
            torch.zeros(num_classes, self.core.n_exc)
        )
        self.register_buffer(
            "fast_weights",
            torch.zeros(
                self.cfg.output_dim,
                num_classes,
                dtype=self.core.input_weight.dtype,
            ),
        )
        self.memory = MemorySubsystem(
            self.core.n_exc,
            working_units=16,
            episodic_capacity=memory_capacity,
            value_dim=num_classes,
        )
        self.memory_state = self.memory.new_state(1, dtype=self.core.input_weight.dtype)
        self.num_classes = num_classes

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        core_output = self.core(inputs)
        logits = self.classifier(core_output.readout[:, -1]) + (
            core_output.readout[:, -1] @ self.fast_weights
        )
        if core_output.working_trace is not None:
            recall_step = (
                inputs[:, -1].abs().sum(dim=1, keepdim=True) == 0
            ).to(logits.dtype)
            logits = logits + torch.nn.functional.linear(
                core_output.working_trace, self.working_classifier
            ) * recall_step
        return logits

    def predict(
        self,
        inputs: torch.Tensor,
        context: Optional[torch.Tensor] = None,
        memory_weight: float = 1.0,
        temperature: float = 1.0,
        use_memory: bool = True,
        state=None,
        track_eligibility: bool = False,
        working_trace: Optional[torch.Tensor] = None,
        fast_trace: Optional[torch.Tensor] = None,
    ) -> SystemOutput:
        if (
            not math.isfinite(memory_weight)
            or not math.isfinite(temperature)
            or not 0.0 <= memory_weight <= 1.0
            or temperature <= 0
        ):
            raise ValueError("memory_weight must be in [0, 1] and temperature must be positive")
        if self.memory_state.episodic.valid.shape[0] != inputs.shape[0]:
            self.memory_state = self.memory.new_state(
                inputs.shape[0], inputs.device, self.core.input_weight.dtype
            )
        core_output = self.core(
            inputs,
            state=state,
            track_eligibility=track_eligibility,
            working_trace=working_trace,
            fast_trace=fast_trace,
        )
        features = core_output.readout[:, -1]
        logits = self.classifier(features) + features @ self.fast_weights
        recall_step = inputs[:, -1].abs().sum(dim=1, keepdim=True) == 0
        if core_output.working_trace is not None:
            slow_logits = torch.nn.functional.linear(
                core_output.working_trace, self.working_classifier
            )
            logits = logits + slow_logits * recall_step.to(logits.dtype)
        keys = core_output.spikes[:, :, :self.core.n_exc].mean(dim=1)
        if context is not None and context.shape != (inputs.shape[0],):
            raise ValueError("context must have shape (batch,)")
        memory_read = self.memory.episodic_memory.read(
            self.memory_state.episodic, keys, meta=context
        )
        if use_memory:
            logits = logits + memory_weight * memory_read.retrieved
        calibrated_logits = logits / temperature
        if not torch.isfinite(calibrated_logits).all().item():
            raise ValueError("system produced non-finite logits")
        return SystemOutput(
            calibrated_logits, core_output, features, keys, memory_read,
            recall_step.squeeze(1),
        )

    @torch.no_grad()
    def update_fast_plasticity(
        self,
        output: SystemOutput,
        targets: torch.Tensor,
        learning_rate: float,
        astrocyte_gain: float = 1.0,
    ) -> None:
        error = torch.nn.functional.one_hot(targets, self.num_classes).to(
            output.logits.dtype
        ) - torch.softmax(output.logits, dim=1)
        if self.num_classes > 2:
            recall_mask = (
                output.recall_step.to(error.dtype).unsqueeze(1)
                if output.recall_step is not None
                else torch.zeros(
                    error.shape[0], 1, device=error.device, dtype=error.dtype
                )
            )
            recall_error = error * recall_mask
            pattern_error = error * (1.0 - recall_mask)
            classifier_weight = self.classifier.weight.detach().clone()
            local_output_error = error @ classifier_weight
            if output.core.readout_eligibility is not None:
                self.core.readout.weight.add_(
                    0.05 * learning_rate * astrocyte_gain
                    * (
                        local_output_error.transpose(0, 1)
                        @ output.core.readout_eligibility
                    )
                    / max(1, targets.shape[0])
                ).clamp_(-8.0, 8.0)
            if (
                output.core.working_readout_eligibility is not None
                and self.core.working_readout is not None
            ):
                pattern_local_error = local_output_error * (1.0 - recall_mask)
                self.core.working_readout.add_(
                    0.5 * learning_rate * astrocyte_gain
                    * (
                        pattern_local_error.transpose(0, 1)
                        @ output.core.working_readout_eligibility
                    )
                    / max(1, targets.shape[0])
                ).clamp_(-8.0, 8.0)
            working_trace = output.core.working_trace
            if working_trace is not None:
                working_trace = working_trace / working_trace.square().mean(
                    dim=1, keepdim=True
                ).sqrt().clamp_min(1e-3)
                self.working_classifier.add_(
                    learning_rate * astrocyte_gain
                    * (
                        recall_error.transpose(0, 1) @ working_trace
                    )
                    / max(1, targets.shape[0])
                ).clamp_(-8.0, 8.0)
            local_neuron_error = local_output_error @ self.core.readout.weight
            local_neuron_error = torch.nn.functional.pad(
                local_neuron_error, (0, self.core.n_inh)
            )
            eligibility = output.features
            feature_scale = eligibility.square().mean(dim=1, keepdim=True).sqrt()
            eligibility = eligibility / feature_scale.clamp_min(1e-3)
            normalized_error = pattern_error / max(1, error.shape[0])
            self.classifier.weight.add_(
                learning_rate * astrocyte_gain
                * (normalized_error.transpose(0, 1) @ eligibility)
            ).clamp_(-3.0, 3.0)
            self.classifier.bias.add_(
                learning_rate * astrocyte_gain * normalized_error.sum(dim=0)
            ).clamp_(-3.0, 3.0)
            self.fast_weights.add_(
                learning_rate * astrocyte_gain
                * (eligibility.transpose(0, 1) @ normalized_error)
            ).clamp_(-3.0, 3.0)
            input_trace = output.core.eligibility_input
            recurrent_trace = output.core.eligibility_recurrent
            if input_trace is not None and recurrent_trace is not None:
                divisor = max(1, targets.shape[0])
                input_delta = torch.einsum(
                    "bn,bnd->nd", local_neuron_error, input_trace
                ) / divisor
                recurrent_delta = torch.einsum(
                    "bn,bnm->nm", local_neuron_error, recurrent_trace
                ) / divisor
                recurrent_delta = (
                    recurrent_delta
                    * self.core.recurrent_sign.unsqueeze(0)
                    * self.core.recurrent_mask
                    * torch.sigmoid(self.core.recurrent_raw)
                )
                rate = 0.01 * learning_rate * astrocyte_gain
                self.core.input_weight.add_(rate * input_delta).clamp_(-8.0, 8.0)
                self.core.recurrent_raw.add_(
                    rate * recurrent_delta
                ).clamp_(-8.0, 8.0)
            return
        self.fast_weights.add_(
            learning_rate * output.features.transpose(0, 1) @ error
        ).clamp_(-3.0, 3.0)

    @torch.no_grad()
    def store_memory(
        self,
        output: SystemOutput,
        targets: torch.Tensor,
        context: torch.Tensor,
    ) -> None:
        if targets.shape != (output.features.shape[0],):
            raise ValueError("targets must have shape (batch,)")
        if context.shape != targets.shape:
            raise ValueError("context must have shape (batch,)")
        working = output.core.spikes[:, :, :self.core.n_exc].mean(dim=1)
        if self.memory_state.working.shape != (working.shape[0], self.memory.working_memory.n_units):
            self.memory_state = self.memory.new_state(
                working.shape[0], working.device, working.dtype
            )
        self.memory_state.working, _ = self.memory.working_memory.step(
            working, self.memory_state.working
        )
        values = torch.nn.functional.one_hot(targets, self.num_classes).to(working.dtype)
        self.memory_state.episodic = self.memory.episodic_memory.write(
            self.memory_state.episodic,
            output.memory_keys,
            values,
            meta=context,
        )

    def reset_state(self, keep_episodic: bool = True) -> None:
        self.memory_state = self.memory.reset_state(
            self.memory_state, keep_episodic=keep_episodic
        )
