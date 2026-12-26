"""Working, episodic, and replay memory components for GENESIS systems."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Optional

import torch
from torch import nn
from torch.nn import functional as F


def _require_finite(name: str, tensor: torch.Tensor) -> None:
    if not torch.isfinite(tensor).all().item():
        raise ValueError(f"{name} contains NaN or Inf")


class SurpriseDetector:
    """Track prediction loss and temporarily gate memory and plasticity after spikes."""

    def __init__(
        self,
        ema_rate: float = 0.1,
        spike_ratio: float = 1.5,
        min_spike: float = 0.1,
        duration: int = 5,
        memory_weight: float = 0.2,
        plasticity_boost: float = 3.0,
    ):
        if (
            not all(math.isfinite(value) for value in (
                ema_rate, spike_ratio, min_spike, memory_weight, plasticity_boost
            ))
            or not 0.0 < ema_rate <= 1.0
            or spike_ratio <= 1.0
            or min_spike < 0
        ):
            raise ValueError("invalid surprise detector thresholds")
        if duration < 1 or not 0.0 <= memory_weight <= 1.0 or plasticity_boost < 1.0:
            raise ValueError("invalid surprise detector gating settings")
        self.ema_rate = ema_rate
        self.spike_ratio = spike_ratio
        self.min_spike = min_spike
        self.duration = duration
        self.damped_memory_weight = memory_weight
        self.plasticity_boost = plasticity_boost
        self.loss_ema: Optional[float] = None
        self.remaining = 0

    @property
    def active(self) -> bool:
        return self.remaining > 0

    @property
    def memory_weight(self) -> float:
        return self.damped_memory_weight if self.active else 1.0

    @property
    def plasticity_scale(self) -> float:
        return self.plasticity_boost if self.active else 1.0

    def observe(self, loss: float | torch.Tensor) -> bool:
        value = loss.detach().item() if isinstance(loss, torch.Tensor) else float(loss)
        if not math.isfinite(value) or value < 0:
            raise ValueError("prediction loss must be finite and non-negative")
        spike = self.loss_ema is not None and (
            value - self.loss_ema >= self.min_spike
            and value >= self.loss_ema * self.spike_ratio
        )
        if self.loss_ema is None:
            self.loss_ema = value
        else:
            self.loss_ema += self.ema_rate * (value - self.loss_ema)
        self.remaining = self.duration if spike else max(0, self.remaining - 1)
        return spike


class GatedWorkingMemory(nn.Module):
    """Gated leaky memory updated from neural activity."""

    def __init__(self, n_in: int, n_units: int, gate_bias: float = -2.0):
        super().__init__()
        if n_in < 1 or n_units < 1:
            raise ValueError("n_in and n_units must be >= 1")
        if not math.isfinite(gate_bias):
            raise ValueError("gate_bias must be finite")
        self.n_units = n_units
        self.gate = nn.Linear(n_in, n_units)
        self.candidate = nn.Linear(n_in, n_units)
        with torch.no_grad():
            self.gate.bias.fill_(gate_bias)

    def init_state(self, batch_size: int, device=None, dtype=None) -> torch.Tensor:
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        parameter = self.gate.weight
        return torch.zeros(
            batch_size,
            self.n_units,
            device=device if device is not None else parameter.device,
            dtype=dtype if dtype is not None else parameter.dtype,
        )

    def step(self, features: torch.Tensor, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if features.ndim != 2 or features.shape[1] != self.gate.in_features:
            raise ValueError(f"features must have shape (batch, {self.gate.in_features})")
        if state.shape != (features.shape[0], self.n_units):
            raise ValueError(f"state must have shape (batch, {self.n_units})")
        _require_finite("features", features)
        _require_finite("working-memory state", state)
        gate = torch.sigmoid(self.gate(features))
        candidate = torch.tanh(self.candidate(features))
        updated = (1.0 - gate) * state + gate * candidate
        _require_finite("working-memory output", updated)
        return updated, gate


@dataclass
class EpisodicStore:
    keys: torch.Tensor
    values: torch.Tensor
    valid: torch.Tensor
    age: torch.Tensor
    meta: torch.Tensor
    ptr: torch.Tensor

    def clone(self) -> "EpisodicStore":
        return EpisodicStore(
            *(tensor.clone() for tensor in (
                self.keys, self.values, self.valid, self.age, self.meta, self.ptr
            ))
        )


@dataclass
class EpisodicRead:
    retrieved: torch.Tensor
    score: torch.Tensor
    index: torch.Tensor
    valid: torch.Tensor


class EpisodicMemory(nn.Module):
    """Detached FIFO key/value memory with cosine-similarity retrieval."""

    def __init__(
        self,
        key_dim: int,
        value_dim: int,
        capacity: int,
        topk: int = 1,
        temperature: float = 0.05,
        min_score: float = 0.0,
    ):
        super().__init__()
        if min(key_dim, value_dim, capacity, topk) < 1 or topk > capacity:
            raise ValueError("dimensions/capacity must be positive and topk <= capacity")
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("temperature must be > 0")
        if not math.isfinite(min_score):
            raise ValueError("min_score must be finite")
        self.key_dim = key_dim
        self.value_dim = value_dim
        self.capacity = capacity
        self.topk = topk
        self.temperature = temperature
        self.min_score = min_score

    def init_store(self, batch_size: int, device=None, dtype=None) -> EpisodicStore:
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        device = device if device is not None else torch.device("cpu")
        dtype = dtype if dtype is not None else torch.get_default_dtype()
        return EpisodicStore(
            torch.zeros(batch_size, self.capacity, self.key_dim, device=device, dtype=dtype),
            torch.zeros(batch_size, self.capacity, self.value_dim, device=device, dtype=dtype),
            torch.zeros(batch_size, self.capacity, dtype=torch.bool, device=device),
            torch.full((batch_size, self.capacity), -1, dtype=torch.long, device=device),
            torch.full((batch_size, self.capacity), -1, dtype=torch.long, device=device),
            torch.zeros(batch_size, dtype=torch.long, device=device),
        )

    def write(
        self,
        store: EpisodicStore,
        key: torch.Tensor,
        value: torch.Tensor,
        write_mask: Optional[torch.Tensor] = None,
        meta: Optional[torch.Tensor] = None,
    ) -> EpisodicStore:
        batch_size = store.valid.shape[0]
        if store.valid.shape != (batch_size, self.capacity):
            raise ValueError("store shape does not match episodic-memory capacity")
        if key.shape != (batch_size, self.key_dim) or value.shape != (batch_size, self.value_dim):
            raise ValueError("key/value shape does not match episodic-memory dimensions")
        _require_finite("episodic keys", key)
        _require_finite("episodic values", value)
        mask = (
            torch.ones(batch_size, dtype=torch.bool, device=key.device)
            if write_mask is None else write_mask.to(device=key.device, dtype=torch.bool)
        )
        if mask.shape != (batch_size,):
            raise ValueError("write_mask must have shape (batch,)")
        slots = store.ptr.to(key.device) % self.capacity
        selected = F.one_hot(slots, self.capacity).to(torch.bool) & mask.unsqueeze(1)
        keys = torch.where(selected.unsqueeze(2), key.detach().unsqueeze(1), store.keys)
        values = torch.where(selected.unsqueeze(2), value.detach().unsqueeze(1), store.values)
        valid = store.valid | selected
        age = torch.where(selected, store.ptr.to(key.device).unsqueeze(1), store.age)
        if meta is None:
            metadata = torch.full((batch_size,), -1, dtype=torch.long, device=key.device)
        else:
            metadata = meta.to(device=key.device, dtype=torch.long)
            if metadata.shape != (batch_size,):
                raise ValueError("meta must have shape (batch,)")
        new_meta = torch.where(selected, metadata.unsqueeze(1), store.meta)
        return EpisodicStore(keys, values, valid, age, new_meta, store.ptr + mask.to(torch.long))

    def read(
        self,
        store: EpisodicStore,
        query: torch.Tensor,
        meta: Optional[torch.Tensor] = None,
    ) -> EpisodicRead:
        batch_size = store.valid.shape[0]
        if query.shape != (batch_size, self.key_dim):
            raise ValueError("query shape does not match episodic-memory dimensions")
        _require_finite("episodic query", query)
        eligible = store.valid
        if meta is not None:
            context = meta.to(device=store.meta.device, dtype=torch.long)
            if context.shape != (batch_size,):
                raise ValueError("meta must have shape (batch,)")
            eligible = eligible & (store.meta == context.unsqueeze(1))
        normalized_query = F.normalize(query.detach(), dim=1, eps=1e-8)
        normalized_keys = F.normalize(store.keys, dim=2, eps=1e-8)
        scores = torch.einsum("bd,bmd->bm", normalized_query, normalized_keys)
        any_valid = eligible.any(dim=1)
        top_scores, top_indices = scores.masked_fill(~eligible, -1e4).topk(
            min(self.topk, self.capacity), dim=1
        )
        weights = (
            torch.ones_like(top_scores)
            if top_scores.shape[1] == 1
            else torch.softmax(top_scores / self.temperature, dim=1)
        )
        retrieved_values = torch.gather(
            store.values,
            1,
            top_indices.unsqueeze(2).expand(-1, -1, self.value_dim),
        )
        retrieved = (weights.unsqueeze(2) * retrieved_values).sum(dim=1)
        best_score = top_scores[:, 0]
        valid = any_valid & (best_score >= self.min_score)
        retrieved = retrieved * valid.unsqueeze(1).to(retrieved.dtype)
        return EpisodicRead(
            retrieved,
            torch.where(any_valid, best_score, torch.zeros_like(best_score)),
            torch.where(valid, top_indices[:, 0], torch.full_like(top_indices[:, 0], -1)),
            valid,
        )


@dataclass
class MemoryState:
    working: torch.Tensor
    episodic: EpisodicStore


class MemorySubsystem(nn.Module):
    """Groups working and episodic memory and provides explicit state reset semantics."""

    def __init__(
        self,
        feature_dim: int,
        working_units: int = 16,
        episodic_capacity: int = 64,
        gate_bias: float = -2.0,
        value_dim: Optional[int] = None,
    ):
        super().__init__()
        self.working_memory = GatedWorkingMemory(feature_dim, working_units, gate_bias)
        self.episodic_memory = EpisodicMemory(
            feature_dim,
            feature_dim if value_dim is None else value_dim,
            episodic_capacity,
        )

    def new_state(self, batch_size: int, device=None, dtype=None) -> MemoryState:
        return MemoryState(
            self.working_memory.init_state(batch_size, device=device, dtype=dtype),
            self.episodic_memory.init_store(batch_size, device=device, dtype=dtype),
        )

    def reset_state(self, state: MemoryState, keep_episodic: bool = True) -> MemoryState:
        fresh = self.new_state(state.working.shape[0], state.working.device, state.working.dtype)
        if keep_episodic:
            fresh.episodic = state.episodic
        return fresh


class ReplayBuffer:
    """Seeded reservoir buffer for observed input/target pairs."""

    def __init__(self, capacity: int, seed: int = 0):
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        self.capacity = capacity
        self.seed = seed
        self._rng = random.Random(seed)
        self._items: list[tuple[torch.Tensor, torch.Tensor]] = []
        self.seen = 0

    def __len__(self) -> int:
        return len(self._items)

    def clear(self) -> None:
        self._items.clear()
        self.seen = 0
        self._rng = random.Random(self.seed)

    def record(self, inputs: torch.Tensor, targets: torch.Tensor) -> int:
        if inputs.ndim < 2 or targets.ndim < 1 or inputs.shape[0] != targets.shape[0]:
            raise ValueError("inputs and targets must have matching batch dimensions")
        _require_finite("replay inputs", inputs)
        if targets.is_floating_point():
            _require_finite("replay targets", targets)
        stored = 0
        for index in range(inputs.shape[0]):
            item = (inputs[index].detach().cpu().clone(), targets[index].detach().cpu().clone())
            self.seen += 1
            if len(self._items) < self.capacity:
                self._items.append(item)
                stored += 1
            else:
                slot = self._rng.randrange(self.seen)
                if slot < self.capacity:
                    self._items[slot] = item
                    stored += 1
        return stored

    def sample(self, count: int, device=None) -> tuple[torch.Tensor, torch.Tensor]:
        if count < 1:
            raise ValueError("count must be >= 1")
        if not self._items:
            raise ValueError("replay buffer is empty")
        selected = [self._items[self._rng.randrange(len(self._items))] for _ in range(count)]
        inputs, targets = zip(*selected)
        return (
            torch.stack(inputs).to(device=device),
            torch.stack(targets).to(device=device),
        )


def _model_logits(model_output):
    if isinstance(model_output, torch.Tensor):
        return model_output
    if hasattr(model_output, "logits"):
        return model_output.logits
    if hasattr(model_output, "readout"):
        return model_output.readout
    raise TypeError("system.forward must return logits or an object with logits/readout")


def _classification_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    if logits.ndim == targets.ndim + 1 and logits.shape[:-1] == targets.shape:
        return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))
    if logits.ndim == 3 and targets.ndim == 1 and logits.shape[0] == targets.shape[0]:
        logits = logits[:, -1]
    if logits.ndim != 2 or targets.ndim != 1 or logits.shape[0] != targets.shape[0]:
        raise ValueError("classification logits/targets must have shapes (B,C)/(B,) or (B,T,C)/(B,T)")
    return F.cross_entropy(logits, targets.long())


class Consolidator:
    """Apply new-task and replay losses without modifying external memory state."""

    def __init__(self, system: nn.Module, buffer: ReplayBuffer, lr: float = 3e-3, weight: float = 1.0):
        if not math.isfinite(lr) or not math.isfinite(weight) or lr <= 0 or weight < 0:
            raise ValueError("lr must be > 0 and weight must be >= 0")
        self.system = system
        self.buffer = buffer
        self.weight = weight
        parameters = [parameter for parameter in system.parameters() if parameter.requires_grad]
        if not parameters:
            raise ValueError("system has no trainable parameters")
        self.opt = torch.optim.Adam(parameters, lr=lr)

    def step(
        self,
        new_batch: Optional[tuple[torch.Tensor, torch.Tensor]],
        n_replay: int = 8,
    ) -> dict[str, float]:
        self.system.train()
        loss = None
        info: dict[str, float] = {}
        if new_batch is not None:
            new_inputs, new_targets = new_batch
            new_loss = _classification_loss(
                _model_logits(self.system(new_inputs)),
                new_targets,
            )
            _require_finite("new-task loss", new_loss)
            loss = new_loss
            info["new"] = new_loss.detach().item()
        if len(self.buffer):
            replay_inputs, replay_targets = self.buffer.sample(
                n_replay,
                device=next(self.system.parameters()).device,
            )
            replay_loss = _classification_loss(
                _model_logits(self.system(replay_inputs)),
                replay_targets,
            )
            _require_finite("replay loss", replay_loss)
            loss = self.weight * replay_loss if loss is None else loss + self.weight * replay_loss
            info["replay"] = replay_loss.detach().item()
        if loss is None:
            raise ValueError("nothing to consolidate")
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        parameters = [parameter for parameter in self.system.parameters() if parameter.requires_grad]
        torch.nn.utils.clip_grad_norm_(parameters, 5.0)
        if any(parameter.grad is not None and not torch.isfinite(parameter.grad).all().item()
               for parameter in parameters):
            raise ValueError("consolidation produced non-finite gradients")
        self.opt.step()
        if any(not torch.isfinite(parameter).all().item() for parameter in parameters):
            raise ValueError("consolidation produced non-finite parameters")
        homeostasis_step = getattr(self.system, "homeostasis_step", None)
        if homeostasis_step is not None:
            homeostasis_step()
        return info
