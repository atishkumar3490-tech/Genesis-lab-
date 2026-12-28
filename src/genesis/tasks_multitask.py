"""Seeded four-class pattern and delayed-recall benchmark tasks."""

from __future__ import annotations

from dataclasses import dataclass
import random

import torch
from torch.nn import functional as F


INPUT_DIM = 8
NUM_CLASSES = 4
PHASES = ("stable", "shifted", "drifting")
RECALL_CUE_AMPLITUDE = 4.0


@dataclass(frozen=True)
class MultiTaskBatch:
    inputs: torch.Tensor
    targets: torch.Tensor
    task: str
    phase: str


class MultiTaskSequenceEnvironment:
    """Generate reproducible pattern and delayed-cue examples."""

    def __init__(self, seed: int = 0):
        self.seed = seed
        self._rng = random.Random(seed)

    @staticmethod
    def _phase_index(phase: int | str) -> int:
        if isinstance(phase, str):
            try:
                return PHASES.index(phase)
            except ValueError as error:
                raise ValueError(f"unknown phase: {phase}") from error
        if phase < 0:
            raise ValueError("phase must be non-negative")
        return phase % len(PHASES)

    @staticmethod
    def _label(class_id: int, phase_index: int) -> int:
        if phase_index == 0:
            return class_id
        if phase_index == 1:
            return (class_id + 1) % NUM_CLASSES
        return (class_id + (1 if class_id % 2 == 0 else 3)) % NUM_CLASSES

    def generate_pattern_batch(
        self,
        batch_size: int,
        phase: int | str = 0,
        device: str | torch.device = "cpu",
    ) -> MultiTaskBatch:
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        phase_index = self._phase_index(phase)
        class_ids = [self._rng.randrange(NUM_CLASSES) for _ in range(batch_size)]
        # A redundant two-symbol motif makes the class explicit in the sequence.
        symbols = [
            [class_id, 4 + class_id, class_id, 4 + class_id]
            for class_id in class_ids
        ]
        inputs = F.one_hot(
            torch.tensor(symbols, dtype=torch.long), num_classes=INPUT_DIM
        ).to(device=device, dtype=torch.float32)
        targets = torch.tensor(
            [self._label(class_id, phase_index) for class_id in class_ids],
            dtype=torch.long,
            device=device,
        )
        return MultiTaskBatch(inputs, targets, "pattern", PHASES[phase_index])

    def generate_delayed_recall_batch(
        self,
        batch_size: int,
        delay_steps: int = 4,
        phase: int | str = 0,
        device: str | torch.device = "cpu",
    ) -> MultiTaskBatch:
        if batch_size < 1 or delay_steps < 1:
            raise ValueError("batch_size and delay_steps must be positive")
        phase_index = self._phase_index(phase)
        class_ids = [self._rng.randrange(NUM_CLASSES) for _ in range(batch_size)]
        symbols = []
        for class_id in class_ids:
            distractors = [
                0.15 * F.one_hot(
                    torch.tensor(self._rng.randrange(4, INPUT_DIM)),
                    num_classes=INPUT_DIM,
                ).to(torch.float32)
                for _ in range(delay_steps)
            ]
            symbols.append([class_id, *distractors, torch.zeros(INPUT_DIM)])
        inputs = torch.stack([
            torch.stack((
                RECALL_CUE_AMPLITUDE
                * F.one_hot(
                    torch.tensor(sequence[0]), num_classes=INPUT_DIM
                ).float(),
                *sequence[1:],
            ))
            for sequence in symbols
        ]).to(device=device)
        targets = torch.tensor(
            [self._label(class_id, phase_index) for class_id in class_ids],
            dtype=torch.long,
            device=device,
        )
        return MultiTaskBatch(inputs, targets, "delayed_recall", PHASES[phase_index])

    def generate_multitask_batch(
        self,
        batch_size: int,
        delay_steps: int = 4,
        phase: int | str = 0,
        device: str | torch.device = "cpu",
    ) -> tuple[MultiTaskBatch, MultiTaskBatch]:
        """Return both task batches from one advancing, seeded stream."""
        return (
            self.generate_pattern_batch(batch_size, phase, device),
            self.generate_delayed_recall_batch(
                batch_size, delay_steps, phase, device
            ),
        )
