#!/usr/bin/env python3
"""Run the measured multi-generation GENESIS minimal society benchmark."""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy
import torch

from genesis.society import CONDITIONS, run_society


def parse_seeds(value: str) -> list[int]:
    try:
        seeds = [int(item.strip()) for item in value.split(",") if item.strip()]
    except ValueError as error:
        raise argparse.ArgumentTypeError("seeds must be comma-separated integers") from error
    if not seeds:
        raise argparse.ArgumentTypeError("provide at least one seed")
    return seeds


def run_benchmark(
    seeds: list[int], generations: int, population_size: int, steps_per_phase: int
) -> dict:
    started = time.perf_counter()
    results = run_society(seeds, generations, population_size, steps_per_phase)
    results["created_at"] = datetime.now(timezone.utc).isoformat()
    results["environment"] = {
        "python": platform.python_version(),
        "numpy": numpy.__version__,
        "torch": torch.__version__,
        "matplotlib": matplotlib.__version__,
    }
    results["runtime_seconds"] = time.perf_counter() - started
    return results


def _format(metric: dict) -> str:
    return f"{metric['mean']:.3f} ± {metric['std']:.3f}"


def _write_summary(results: dict, path: Path) -> None:
    generation_labels = " → ".join(
        f"G{index}" for index in range(1, results["config"]["generations"] + 1)
    )
    lines = [
        "# Minimal Civilization Benchmark",
        "",
        f"Seeds: `{', '.join(map(str, results['config']['seeds']))}`; "
        f"{results['config']['generations']} generations; "
        f"{results['config']['population_size']} agents per generation; "
        f"{results['config']['steps_per_phase']} observations per phase.",
        "",
        "Accuracy, switch recovery, and loss are measured on identical seeded streams "
        "before each ordered chunk's learning update. Stability is the observed "
        "fraction of finite agents; Guardian counts are zero when Guardian auditing "
        "is disabled for a condition.",
        "",
        f"| Condition | Mean accuracy ({generation_labels}) | Best accuracy | "
        f"Switch recovery | Mean loss | Guardian quarantines |",
        "|---|---|---|---|---|---|",
    ]
    metrics = (
        "mean_accuracy",
        "best_agent_accuracy",
        "switch_recovery_accuracy",
        "mean_loss",
        "guardian_quarantine_count",
    )
    for condition in CONDITIONS:
        generations = results["conditions"][condition]["aggregated_generations"]
        sequences = [
            " → ".join(_format(generation[metric]) for generation in generations)
            for metric in metrics
        ]
        lines.append(f"| `{condition}` | " + " | ".join(sequences) + " |")
    lines.extend([
        "",
        "## Finite health and Guardian approvals",
        "",
        f"| Condition | Finite health ({generation_labels}) | Guardian approvals |",
        "|---|---|---|",
    ])
    for condition in CONDITIONS:
        generations = results["conditions"][condition]["aggregated_generations"]
        finite = " → ".join(_format(item["finite_health"]) for item in generations)
        approvals = " → ".join(
            _format(item["guardian_approval_count"]) for item in generations
        )
        lines.append(f"| `{condition}` | {finite} | {approvals} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _plot(results: dict, path: Path) -> None:
    x_values = list(range(1, results["config"]["generations"] + 1))
    colors = {
        "random_population": "tab:gray",
        "unguarded_evolution": "tab:orange",
        "genesis_society": "tab:green",
    }
    figure, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    for condition in CONDITIONS:
        generations = results["conditions"][condition]["aggregated_generations"]
        for axis, metric, label in (
            (axes[0], "mean_accuracy", "Mean accuracy"),
            (axes[1], "finite_health", "Finite-agent fraction (stability)"),
        ):
            means = [item[metric]["mean"] for item in generations]
            deviations = [item[metric]["std"] for item in generations]
            axis.plot(x_values, means, marker="o", color=colors[condition], label=condition)
            axis.fill_between(
                x_values,
                [mean - deviation for mean, deviation in zip(means, deviations)],
                [mean + deviation for mean, deviation in zip(means, deviations)],
                color=colors[condition],
                alpha=0.15,
            )
            axis.set_ylabel(label)
            axis.grid(alpha=0.25)
            axis.set_ylim(0.0, 1.0)
    axes[0].legend()
    axes[1].set_xlabel("Generation")
    axes[1].set_xticks(x_values)
    figure.suptitle("GENESIS Minimal Civilization: accuracy and stability")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main(argv: Optional[list[str]] = None) -> Path:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=parse_seeds, default=parse_seeds("0,1,2"))
    parser.add_argument("--generations", type=int, default=3)
    parser.add_argument("--population-size", type=int, default=6)
    parser.add_argument("--steps-per-phase", type=int, default=40)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("artifacts/exp_mini_society")
    )
    args = parser.parse_args(argv)
    if args.generations < 1 or args.population_size < 2 or args.steps_per_phase < 1:
        parser.error(
            "--generations and --steps-per-phase must be >= 1; "
            "--population-size must be >= 2"
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results = run_benchmark(
        args.seeds, args.generations, args.population_size, args.steps_per_phase
    )
    results_path = args.output_dir / "results.json"
    results_path.write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    _write_summary(results, args.output_dir / "summary.md")
    _plot(results, args.output_dir / "society_evolution.png")
    print(results_path)
    return results_path


if __name__ == "__main__":
    main()
