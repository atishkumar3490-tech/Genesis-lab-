#!/usr/bin/env python3
"""Evaluate reusable GENESIS agents on a seeded five-phase rule-switch stream."""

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
from torch.nn import functional as F

from genesis import GenesisAgent, NIEConfig


CONDITIONS = (
    "static_baseline",
    "plasticity_only",
    "genesis_v1",
    "genesis_v2_surprise",
)
PHASES = ("phase_a1", "phase_b1", "phase_a2", "phase_b2", "phase_a3")
SYMBOLS = 8
INPUT_STEPS = 4
SWITCH_WINDOW = 15
REPLAY_BATCH = 4
AGENT_CONFIG = {
    "n_neurons": 32,
    "ei_ratio": 0.75,
    "input_dim": SYMBOLS,
    "output_dim": 16,
    "connection_prob": 0.25,
    "learning_rate": 0.1,
    "consolidate_lr": 0.015,
    "memory_capacity": 128,
    "replay_capacity": 256,
    "surprise_ema_rate": 0.1,
    "surprise_spike_ratio": 1.5,
    "surprise_min_spike": 0.1,
    "surprise_duration": 5,
    "surprise_memory_weight": 0.2,
    "surprise_plasticity_boost": 3.0,
    "surprise_temperature": 1.5,
}


def parse_seeds(value: str) -> list[int]:
    try:
        seeds = [int(item.strip()) for item in value.split(",") if item.strip()]
    except ValueError as error:
        raise argparse.ArgumentTypeError("seeds must be comma-separated integers") from error
    if not seeds:
        raise argparse.ArgumentTypeError("provide at least one seed")
    return seeds


def _mapping(symbol: int, phase_index: int) -> int:
    return (symbol // 2) % 2 if phase_index % 2 else symbol % 2


def _phase_inputs(seed: int, phase_index: int, steps: int) -> list[int]:
    rng = random.Random((seed + 1) * 1009 + phase_index)
    return [rng.randrange(SYMBOLS) for _ in range(steps)]


def _encode(symbol: int, dtype: torch.dtype) -> torch.Tensor:
    encoded = F.one_hot(torch.tensor([symbol]), num_classes=SYMBOLS).to(dtype=dtype)
    return encoded.unsqueeze(1).expand(1, INPUT_STEPS, SYMBOLS).contiguous()


def _make_agent(seed: int, condition: str) -> GenesisAgent:
    config = NIEConfig(
        n_neurons=AGENT_CONFIG["n_neurons"],
        ei_ratio=AGENT_CONFIG["ei_ratio"],
        input_dim=AGENT_CONFIG["input_dim"],
        output_dim=AGENT_CONFIG["output_dim"],
        connection_prob=AGENT_CONFIG["connection_prob"],
        seed=seed,
        homeostasis_enabled=False,
    )
    settings = {
        "memory_enabled": condition in ("genesis_v1", "genesis_v2_surprise"),
        "surprise_gating": condition == "genesis_v2_surprise",
        "context_aware": condition == "genesis_v2_surprise",
        "calibrate": condition == "genesis_v2_surprise",
    }
    return GenesisAgent(
        config=config,
        num_classes=2,
        learning_rate=AGENT_CONFIG["learning_rate"],
        consolidate_lr=AGENT_CONFIG["consolidate_lr"],
        memory_capacity=AGENT_CONFIG["memory_capacity"],
        replay_capacity=AGENT_CONFIG["replay_capacity"],
        seed=seed,
        **settings,
    )


def _run_condition(seed: int, condition: str, steps_per_phase: int) -> dict:
    agent = _make_agent(seed, condition)
    phases: dict[str, dict] = {}
    curves: dict[str, dict[str, list[float]]] = {}
    switch_recovery: dict[str, float] = {}
    nan_count = 0
    inf_count = 0
    for phase_index, phase in enumerate(PHASES):
        observations = _phase_inputs(seed, phase_index, steps_per_phase)
        accuracies: list[float] = []
        losses: list[float] = []
        excitatory_rates: list[float] = []
        inhibitory_rates: list[float] = []
        for symbol in observations:
            inputs = _encode(symbol, agent.system.core.input_weight.dtype)
            target = torch.tensor([_mapping(symbol, phase_index)], dtype=torch.long)
            agent.system.eval()
            with torch.no_grad():
                output = agent.predict(inputs)
                loss = F.cross_entropy(output.logits, target)
                prediction = output.logits.argmax(dim=1)
                rates = output.core.rates[0]
            checked = torch.cat((output.logits.flatten(), loss.reshape(1), rates))
            nan_count += int(torch.isnan(checked).sum().detach().item())
            inf_count += int(torch.isinf(checked).sum().detach().item())
            correct = float((prediction == target).float().mean().detach().item())
            accuracies.append(correct)
            losses.append(loss.detach().item())
            excitatory_rates.append(
                rates[:agent.system.core.n_exc].mean().detach().item()
            )
            inhibitory_rates.append(
                rates[agent.system.core.n_exc:].mean().detach().item()
            )
            if condition != "static_baseline":
                agent.observe(
                    target,
                    output,
                    update_fast_plasticity=True,
                    store_memory=condition in ("genesis_v1", "genesis_v2_surprise"),
                )
            if condition in ("genesis_v1", "genesis_v2_surprise"):
                agent.consolidate((inputs, target), n_replay=REPLAY_BATCH)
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
        if phase_index > 0:
            switch_recovery[phase] = statistics.fmean(
                accuracies[:min(SWITCH_WINDOW, len(accuracies))]
            )
    checked_state = [
        value
        for value in (*agent.system.parameters(), *agent.system.buffers())
        if value.is_floating_point()
    ]
    checked_state.extend([
        agent.system.memory_state.episodic.keys,
        agent.system.memory_state.episodic.values,
    ])
    nan_count += sum(int(torch.isnan(value).sum().detach().item()) for value in checked_state)
    inf_count += sum(int(torch.isinf(value).sum().detach().item()) for value in checked_state)
    e_to_a3 = phases["phase_a1"]["accuracy"] - phases["phase_a3"]["accuracy"]
    return {
        "seed": seed,
        "phases": phases,
        "switch_recovery_accuracy": switch_recovery,
        "mean_switch_recovery_accuracy": statistics.fmean(switch_recovery.values()),
        "forgetting_delta": e_to_a3,
        "curves": curves,
        "health": {
            "finite": nan_count == 0 and inf_count == 0,
            "nan_count": nan_count,
            "inf_count": inf_count,
        },
        "memory": {
            "episodic_writes": int(agent.system.memory_state.episodic.ptr.sum().item()),
            "replay_items": len(agent.replay_buffer),
        },
        "network": {
            "neurons": agent.system.core.n_neurons,
            "excitatory_neurons": agent.system.core.n_exc,
            "inhibitory_neurons": agent.system.core.n_inh,
            "synapses": agent.system.core.synapse_count,
        },
    }


def _mean_std(values: list[float]) -> dict[str, float]:
    return {
        "mean": statistics.fmean(values),
        "std": statistics.pstdev(values) if len(values) > 1 else 0.0,
    }


def _aggregate(trials: list[dict]) -> dict:
    phases = {
        phase: {
            metric: _mean_std([trial["phases"][phase][metric] for trial in trials])
            for metric in ("accuracy", "loss")
        }
        for phase in PHASES
    }
    firing_rates = {
        phase: {
            population: _mean_std([
                trial["phases"][phase]["firing_rates"][population]
                for trial in trials
            ])
            for population in ("excitatory", "inhibitory")
        }
        for phase in PHASES
    }
    recovery_phases = PHASES[1:]
    return {
        "phases": phases,
        "switch_recovery_accuracy": {
            phase: _mean_std([
                trial["switch_recovery_accuracy"][phase] for trial in trials
            ])
            for phase in recovery_phases
        },
        "mean_switch_recovery_accuracy": _mean_std([
            trial["mean_switch_recovery_accuracy"] for trial in trials
        ]),
        "forgetting_delta": _mean_std([
            trial["forgetting_delta"] for trial in trials
        ]),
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
        "benchmark": "five_phase_alternating_rule_switch",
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
            "switch_recovery_window": SWITCH_WINDOW,
            "agent_hyperparameters": AGENT_CONFIG,
            "replay_batch": REPLAY_BATCH,
            "conditions": list(CONDITIONS),
            "condition_settings": {
                condition: {
                    "learning": condition != "static_baseline",
                    "episodic_memory": condition in ("genesis_v1", "genesis_v2_surprise"),
                    "surprise_gating": condition == "genesis_v2_surprise",
                    "context_aware_memory": condition == "genesis_v2_surprise",
                    "confidence_calibration": condition == "genesis_v2_surprise",
                    "consolidation": condition in ("genesis_v1", "genesis_v2_surprise"),
                }
                for condition in CONDITIONS
            },
            "seed_streams_shared_across_conditions": True,
            "phase_a_mapping": "symbol_id % 2",
            "phase_b_mapping": "(symbol_id // 2) % 2",
            "measurement": "online prediction before each observation update",
        },
        "conditions": {},
        "runtime_seconds": 0.0,
    }
    for condition in CONDITIONS:
        trials = [
            _run_condition(seed, condition, steps_per_phase) for seed in seeds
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
    phase_columns = " | ".join(phase.replace("phase_", "").upper() for phase in PHASES)
    lines = [
        "# Five-Phase Rule-Switch Benchmark",
        "",
        f"Seeds: `{', '.join(map(str, results['config']['seeds']))}`; "
        f"{results['config']['steps_per_phase']} observations per phase.",
        "",
        "Measurements are online predictions before each update. Switch recovery "
        f"is accuracy in the first {SWITCH_WINDOW} observations after each switch. "
        "Forgetting delta is Phase A1 accuracy minus Phase A3 accuracy.",
        "",
        f"| Condition | {phase_columns} | Switch recovery | Forgetting delta | E/I firing rate | Finite |",
        "|---|---:|---:|---:|---:|---:|:---:|",
    ]
    for condition in CONDITIONS:
        aggregate = results["conditions"][condition]["aggregated"]
        phase_accuracy = " | ".join(
            _format_metric(aggregate["phases"][phase]["accuracy"])
            for phase in PHASES
        )
        excitatory_rate = statistics.fmean(
            aggregate["firing_rates"][phase]["excitatory"]["mean"]
            for phase in PHASES
        )
        inhibitory_rate = statistics.fmean(
            aggregate["firing_rates"][phase]["inhibitory"]["mean"]
            for phase in PHASES
        )
        lines.append(
            f"| `{condition}` | {phase_accuracy} "
            f"| {_format_metric(aggregate['mean_switch_recovery_accuracy'])} "
            f"| {_format_metric(aggregate['forgetting_delta'])} "
            f"| {excitatory_rate:.3f} / {inhibitory_rate:.3f} "
            f"| {aggregate['health']['finite']} |"
        )
    lines.extend(["", "## Mean loss by phase", ""])
    lines.append(f"| Condition | {phase_columns} |")
    lines.append("|---|" + "---:|" * len(PHASES))
    for condition in CONDITIONS:
        aggregate = results["conditions"][condition]["aggregated"]
        phase_loss = " | ".join(
            _format_metric(aggregate["phases"][phase]["loss"])
            for phase in PHASES
        )
        lines.append(f"| `{condition}` | {phase_loss} |")
    lines.extend([
        "",
        "Switch recovery by transition phase (mean ± population standard deviation):",
        "",
        "| Condition | " + " | ".join(phase.replace("phase_", "").upper() for phase in PHASES[1:]) + " |",
        "|---|" + "---:|" * len(PHASES[1:]),
    ])
    for condition in CONDITIONS:
        values = results["conditions"][condition]["aggregated"]["switch_recovery_accuracy"]
        lines.append(
            f"| `{condition}` | "
            + " | ".join(_format_metric(values[phase]) for phase in PHASES[1:])
            + " |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _rolling(values: list[float], window: int) -> list[float]:
    return [
        statistics.fmean(values[max(0, index - window + 1):index + 1])
        for index in range(len(values))
    ]


def _plot_curves(results: dict, path: Path) -> None:
    steps = results["config"]["steps_per_phase"]
    count = len(PHASES) * steps
    x_values = list(range(count))
    figure, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    colors = {
        "static_baseline": "tab:gray",
        "plasticity_only": "tab:blue",
        "genesis_v1": "tab:orange",
        "genesis_v2_surprise": "tab:green",
    }
    for condition in CONDITIONS:
        trials = results["conditions"][condition]["seeds"]
        for axis, metric, ylabel in (
            (axes[0], "accuracy", "Rolling accuracy"),
            (axes[1], "loss", "Rolling cross-entropy loss"),
        ):
            curves = [
                [
                    value
                    for phase in PHASES
                    for value in trial["curves"][phase][metric]
                ]
                for trial in trials
            ]
            rolling = [_rolling(curve, SWITCH_WINDOW) for curve in curves]
            means = [
                statistics.fmean(curve[index] for curve in rolling)
                for index in range(count)
            ]
            axis.plot(x_values, means, color=colors[condition], label=condition)
            axis.set_ylabel(ylabel)
            axis.grid(alpha=0.25)
            for phase_index in range(1, len(PHASES)):
                axis.axvline(
                    phase_index * steps - 0.5,
                    color="black",
                    linewidth=0.8,
                    linestyle="--",
                )
    axes[0].legend()
    axes[1].set_xticks([
        phase_index * steps + (steps - 1) / 2 for phase_index in range(len(PHASES))
    ])
    axes[1].set_xticklabels([phase.replace("phase_", "").upper() for phase in PHASES])
    axes[1].set_xlabel("Observation")
    figure.suptitle("GENESIS five-phase alternating rule-switch benchmark")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main(argv: Optional[list[str]] = None) -> Path:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=parse_seeds, default=parse_seeds("0,1,2"))
    parser.add_argument("--steps-per-phase", type=int, default=80)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("artifacts/exp_rule_switch_v2")
    )
    args = parser.parse_args(argv)
    if args.steps_per_phase < 1:
        parser.error("--steps-per-phase must be >= 1")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results = run_benchmark(args.seeds, args.steps_per_phase)
    results_path = args.output_dir / "results.json"
    summary_path = args.output_dir / "summary.md"
    plot_path = args.output_dir / "learning_curve_v2.png"
    results_path.write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    _write_summary(results, summary_path)
    _plot_curves(results, plot_path)
    print(results_path)
    return results_path


if __name__ == "__main__":
    main()
