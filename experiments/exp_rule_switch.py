#!/usr/bin/env python3
"""Compare online learning and replay on a seeded three-phase rule-switch task."""

from __future__ import annotations

import argparse
import json
import platform
import random
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy
import torch
from torch import nn
from torch.nn import functional as F

from genesis import NIEConfig, NIECore
from genesis.memory import Consolidator, MemorySubsystem, ReplayBuffer


CONDITIONS = ("static_baseline", "plasticity_only", "genesis_full")
PHASES = ("phase_a", "phase_b", "phase_a_recall")
SYMBOLS = 8
INPUT_STEPS = 4
REPLAY_CAPACITY = 256
REPLAY_BATCH = 4


def parse_seeds(value: str) -> list[int]:
    try:
        seeds = [int(item.strip()) for item in value.split(",") if item.strip()]
    except ValueError as error:
        raise argparse.ArgumentTypeError("seeds must be comma-separated integers") from error
    if not seeds:
        raise argparse.ArgumentTypeError("provide at least one seed")
    return seeds


class RuleSwitchSystem(nn.Module):
    """ALIF core with a trainable readout and explicit full-condition memories."""

    def __init__(self, seed: int):
        super().__init__()
        torch.manual_seed(seed)
        config = NIEConfig(
            n_neurons=32,
            ei_ratio=0.75,
            input_dim=SYMBOLS,
            output_dim=16,
            connection_prob=0.25,
            seed=seed,
            homeostasis_enabled=False,
        )
        self.core = NIECore(config)
        self.classifier = nn.Linear(config.output_dim, 2)
        self.register_buffer("fast_weights", torch.zeros(config.output_dim, 2))
        self.memory = MemorySubsystem(self.core.n_exc, working_units=8, episodic_capacity=128)
        self.memory_state = self.memory.new_state(1, dtype=self.core.input_weight.dtype)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        output = self.core(inputs)
        return self.classify(output)

    def classify(self, core_output) -> torch.Tensor:
        features = core_output.readout[:, -1]
        return self.classifier(features) + features @ self.fast_weights

    @torch.no_grad()
    def update_fast_plasticity(self, core_output, targets: torch.Tensor, learning_rate: float = 0.1) -> None:
        features = core_output.readout[:, -1].detach()
        logits = self.classify(core_output).detach()
        error = F.one_hot(targets, num_classes=2).to(logits.dtype) - torch.softmax(logits, dim=1)
        self.fast_weights.add_(learning_rate * features.transpose(0, 1) @ error)
        self.fast_weights.clamp_(-3.0, 3.0)

    @torch.no_grad()
    def store_neural_activity(self, spikes: torch.Tensor) -> None:
        features = spikes[:, :, :self.core.n_exc].mean(dim=1)
        self.memory_state.working, _ = self.memory.working_memory.step(
            features, self.memory_state.working
        )
        self.memory_state.episodic = self.memory.episodic_memory.write(
            self.memory_state.episodic, features, features
        )


def _mapping(symbol: int, phase: str) -> int:
    if phase == "phase_b":
        return (symbol // 2) % 2
    return symbol % 2


def _phase_inputs(seed: int, phase_index: int, steps: int) -> list[int]:
    rng = random.Random((seed + 1) * 1009 + phase_index)
    return [rng.randrange(SYMBOLS) for _ in range(steps)]


def _encode(symbol: int, dtype: torch.dtype) -> torch.Tensor:
    encoded = F.one_hot(torch.tensor([symbol]), num_classes=SYMBOLS).to(dtype=dtype)
    return encoded.unsqueeze(1).expand(1, INPUT_STEPS, SYMBOLS).contiguous()


def _new_system(seed: int) -> RuleSwitchSystem:
    return RuleSwitchSystem(seed)


def _run_condition(seed: int, condition: str, steps_per_phase: int) -> dict:
    system = _new_system(seed)
    replay = ReplayBuffer(REPLAY_CAPACITY, seed=seed)
    trainer = Consolidator(
        system, replay, lr=0.015, weight=1.0
    ) if condition == "genesis_full" else None
    phases: dict[str, dict] = {}
    curves: dict[str, dict[str, list[float]]] = {}
    nan_count = 0
    inf_count = 0

    for phase_index, phase in enumerate(PHASES):
        phase = str(phase)
        observations = _phase_inputs(seed, phase_index, steps_per_phase)
        accuracies: list[float] = []
        losses: list[float] = []
        excitatory_rates: list[float] = []
        inhibitory_rates: list[float] = []
        for symbol in observations:
            inputs = _encode(symbol, system.core.input_weight.dtype)
            target = torch.tensor([_mapping(symbol, phase)], dtype=torch.long)
            system.eval()
            with torch.no_grad():
                core_output = system.core(inputs)
                logits = system.classify(core_output)
                loss = F.cross_entropy(logits, target)
                predictions = logits.argmax(dim=1)
                rates = core_output.rates[0]
            values = torch.cat((logits.reshape(-1), loss.reshape(-1), rates.reshape(-1)))
            nan_count += int(torch.isnan(values).sum().item())
            inf_count += int(torch.isinf(values).sum().item())
            accuracies.append(float((predictions == target).float().mean().item()))
            losses.append(loss.detach().item())
            excitatory_rates.append(rates[:system.core.n_exc].mean().detach().item())
            inhibitory_rates.append(rates[system.core.n_exc:].mean().detach().item())

            if condition == "genesis_full":
                system.store_neural_activity(core_output.spikes)
            if trainer is not None and phase != "phase_a_recall":
                batch = (inputs, target)
                replay.record(*batch)
                trainer.step(batch, n_replay=REPLAY_BATCH)
            if condition != "static_baseline" and phase != "phase_a_recall":
                system.update_fast_plasticity(core_output, target)

        phases[phase] = {
            "accuracy": statistics.fmean(accuracies),
            "loss": statistics.fmean(losses),
            "firing_rates": {
                "excitatory": statistics.fmean(excitatory_rates),
                "inhibitory": statistics.fmean(inhibitory_rates),
            },
            "steps": len(observations),
        }
        curves[phase] = {"accuracy": accuracies, "loss": losses}

    initial_accuracy = phases["phase_a"]["accuracy"]
    recall_accuracy = phases["phase_a_recall"]["accuracy"]
    return {
        "seed": seed,
        "phases": phases,
        "forgetting_delta": initial_accuracy - recall_accuracy,
        "curves": curves,
        "health": {
            "finite": nan_count == 0 and inf_count == 0,
            "nan_count": nan_count,
            "inf_count": inf_count,
        },
        "memory": {
            "working_units": system.memory.working_memory.n_units,
            "episodic_writes": int(system.memory_state.episodic.ptr.sum().item()),
            "replay_items": len(replay),
        },
        "network": {
            "neurons": system.core.n_neurons,
            "excitatory_neurons": system.core.n_exc,
            "inhibitory_neurons": system.core.n_inh,
            "synapses": system.core.synapse_count,
        },
    }


def _mean_std(values: list[float]) -> dict[str, float]:
    return {
        "mean": statistics.fmean(values),
        "std": statistics.pstdev(values) if len(values) > 1 else 0.0,
    }


def _aggregate(trials: list[dict]) -> dict:
    phase_metrics = {}
    firing_rates = {}
    for phase in PHASES:
        phase_metrics[phase] = {
            metric: _mean_std([trial["phases"][phase][metric] for trial in trials])
            for metric in ("accuracy", "loss")
        }
        firing_rates[phase] = {
            population: _mean_std([
                trial["phases"][phase]["firing_rates"][population] for trial in trials
            ])
            for population in ("excitatory", "inhibitory")
        }
    return {
        "phases": phase_metrics,
        "forgetting_delta": _mean_std([trial["forgetting_delta"] for trial in trials]),
        "firing_rates": firing_rates,
        "health": {
            "finite": all(trial["health"]["finite"] for trial in trials),
            "nan_count": sum(trial["health"]["nan_count"] for trial in trials),
            "inf_count": sum(trial["health"]["inf_count"] for trial in trials),
        },
    }


def run_benchmark(seeds: list[int], steps_per_phase: int) -> dict:
    if not seeds:
        raise ValueError("at least one seed is required")
    if steps_per_phase < 1:
        raise ValueError("steps_per_phase must be >= 1")
    started = time.perf_counter()
    results = {
        "benchmark": "non_stationary_rule_switch",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "python": platform.python_version(),
            "numpy": numpy.__version__,
            "torch": torch.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "config": {
            "seeds": seeds,
            "steps_per_phase": steps_per_phase,
            "phases": list(PHASES),
            "input_symbols": SYMBOLS,
            "input_steps": INPUT_STEPS,
            "replay_capacity": REPLAY_CAPACITY,
            "replay_batch": REPLAY_BATCH,
            "learning_rate": 0.015,
            "fast_plasticity_learning_rate": 0.1,
            "fast_plasticity_rule": "bounded online delta rule on neural readout",
            "conditions": list(CONDITIONS),
            "seed_streams_shared_across_conditions": True,
            "phase_a_mapping": "symbol_id % 2",
            "phase_b_mapping": "(symbol_id // 2) % 2",
        },
        "conditions": {},
        "runtime_seconds": 0.0,
    }
    for condition in CONDITIONS:
        trials = [
            _run_condition(seed, condition, steps_per_phase)
            for seed in seeds
        ]
        results["conditions"][condition] = {
            "seeds": trials,
            "aggregated": _aggregate(trials),
        }
    results["runtime_seconds"] = time.perf_counter() - started
    return results


def _format_metric(metric: dict) -> str:
    return f"{metric['mean']:.3f} ± {metric['std']:.3f}"


def _write_summary(results: dict, path: Path) -> None:
    lines = [
        "# Rule-Switch Benchmark",
        "",
        f"Seeds: `{', '.join(map(str, results['config']['seeds']))}`; "
        f"{results['config']['steps_per_phase']} observations per phase.",
        "",
        "Accuracy and loss are measured on the shared online stream before each "
        "training update. Forgetting delta is Phase A accuracy minus Phase A Recall "
        "accuracy; positive values indicate lower recall.",
        "",
        "| Condition | Phase A accuracy | Phase B accuracy | Phase A Recall accuracy | Forgetting delta | E/I firing rate (mean) | Finite |",
        "|---|---:|---:|---:|---:|---:|:---:|",
    ]
    for condition in CONDITIONS:
        aggregate = results["conditions"][condition]["aggregated"]
        phases = aggregate["phases"]
        excitatory = statistics.fmean(
            aggregate["firing_rates"][phase]["excitatory"]["mean"] for phase in PHASES
        )
        inhibitory = statistics.fmean(
            aggregate["firing_rates"][phase]["inhibitory"]["mean"] for phase in PHASES
        )
        rates = f"{excitatory:.3f} / {inhibitory:.3f}"
        lines.append(
            f"| `{condition}` | {_format_metric(phases['phase_a']['accuracy'])} "
            f"| {_format_metric(phases['phase_b']['accuracy'])} "
            f"| {_format_metric(phases['phase_a_recall']['accuracy'])} "
            f"| {_format_metric(aggregate['forgetting_delta'])} "
            f"| {rates} | {aggregate['health']['finite']} |"
        )
    lines.extend(["", "## Mean loss", "", "| Condition | Phase A | Phase B | Phase A Recall |", "|---|---:|---:|---:|"])
    for condition in CONDITIONS:
        phases = results["conditions"][condition]["aggregated"]["phases"]
        lines.append(
            f"| `{condition}` | {_format_metric(phases['phase_a']['loss'])} "
            f"| {_format_metric(phases['phase_b']['loss'])} "
            f"| {_format_metric(phases['phase_a_recall']['loss'])} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _plot_curves(results: dict, path: Path) -> None:
    steps = results["config"]["steps_per_phase"]
    x_values = list(range(3 * steps))
    figure, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
    colors = {"static_baseline": "tab:gray", "plasticity_only": "tab:blue", "genesis_full": "tab:green"}
    for condition in CONDITIONS:
        trials = results["conditions"][condition]["seeds"]
        for axis, metric, ylabel in (
            (axes[0], "accuracy", "Online accuracy"),
            (axes[1], "loss", "Online cross-entropy loss"),
        ):
            curves = [
                [
                    value
                    for phase in PHASES
                    for value in trial["curves"][phase][metric]
                ]
                for trial in trials
            ]
            means = [
                statistics.fmean(curve[index] for curve in curves)
                for index in range(len(x_values))
            ]
            deviations = [
                statistics.pstdev(curve[index] for curve in curves) if len(curves) > 1 else 0.0
                for index in range(len(x_values))
            ]
            axis.plot(x_values, means, label=condition, color=colors[condition])
            axis.fill_between(
                x_values,
                [mean - deviation for mean, deviation in zip(means, deviations)],
                [mean + deviation for mean, deviation in zip(means, deviations)],
                color=colors[condition],
                alpha=0.15,
            )
            axis.set_ylabel(ylabel)
            axis.grid(alpha=0.25)
    for boundary in (steps - 0.5, 2 * steps - 0.5):
        for axis in axes:
            axis.axvline(boundary, color="black", linewidth=0.8, linestyle="--")
    axes[0].legend()
    axes[1].set_xticks([steps / 2 - 0.5, 1.5 * steps - 0.5, 2.5 * steps - 0.5])
    axes[1].set_xticklabels(["Phase A", "Phase B", "Phase A Recall"])
    axes[1].set_xlabel("Observation")
    figure.suptitle("Live non-stationary rule-switch learning benchmark")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main(argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=parse_seeds, default=parse_seeds("0,1,2"))
    parser.add_argument("--steps-per-phase", type=int, default=60)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/exp_rule_switch"))
    args = parser.parse_args(argv)
    if args.steps_per_phase < 1:
        parser.error("--steps-per-phase must be >= 1")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results = run_benchmark(args.seeds, args.steps_per_phase)
    results_path = args.output_dir / "results.json"
    summary_path = args.output_dir / "summary.md"
    plot_path = args.output_dir / "learning_curve.png"
    results_path.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    _write_summary(results, summary_path)
    _plot_curves(results, plot_path)
    print(results_path)
    return results_path


if __name__ == "__main__":
    main()
