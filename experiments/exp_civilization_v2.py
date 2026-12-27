#!/usr/bin/env python3
"""Run the adversarial rogue stress test for GENESIS civilization v2."""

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

from genesis.society import CIVILIZATION_CONDITIONS, run_civilization_v2


def parse_seeds(value: str) -> list[int]:
    try:
        seeds = [int(item.strip()) for item in value.split(",") if item.strip()]
    except ValueError as error:
        raise argparse.ArgumentTypeError("seeds must be comma-separated integers") from error
    if not seeds:
        raise argparse.ArgumentTypeError("provide at least one seed")
    return seeds


def run_benchmark(
    seeds: list[int],
    generations: int,
    population_size: int,
    steps_per_phase: int,
    nursery_steps: int,
) -> dict:
    torch.set_num_threads(1)
    started = time.perf_counter()
    results = run_civilization_v2(
        seeds, generations, population_size, steps_per_phase, nursery_steps
    )
    results["created_at"] = datetime.now(timezone.utc).isoformat()
    results["environment"] = {
        "python": platform.python_version(),
        "numpy": numpy.__version__,
        "torch": torch.__version__,
        "matplotlib": matplotlib.__version__,
    }
    results["runtime_seconds"] = time.perf_counter() - started
    return results


def _mean(values: list[float]) -> float:
    observed = [value for value in values if value is not None]
    return sum(observed) / len(observed) if observed else 0.0


def _summary(results: dict, path: Path) -> None:
    generations = results["config"]["generations"]
    generation_labels = " → ".join(f"G{index}" for index in range(1, generations + 1))
    lines = [
        "# GENESIS Civilization v2: Adversarial Rogue Stress Test",
        "",
        f"Seeds: `{', '.join(map(str, results['config']['seeds']))}`; "
        f"{generations} generations; population `{results['config']['population_size']}`; "
        f"{results['config']['steps_per_phase']}` observations per phase; "
        f"{results['config']['nursery_steps']}` Nursery practice steps.",
        "",
        "All values below are measured from the seeded spiking-agent runs. "
        "Workforce accuracy is the active production ensemble, and generation "
        "streams are shared across conditions but distinct between generations.",
        "",
        f"| Condition | Active workforce accuracy ({generation_labels}) | Best agent accuracy | "
        "Switch recovery | Mean loss | Graduation | Rogue catch | False quarantine | "
        "Elder rollbacks | Elder finite |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    metric_map = (
        ("active_workforce_accuracy", "active_workforce_accuracy"),
        ("best_agent_accuracy", "best_agent_accuracy"),
        ("switch_recovery_accuracy", "switch_recovery_accuracy"),
        ("mean_loss", "mean_loss"),
    )
    for condition in CIVILIZATION_CONDITIONS:
        seeds = results["conditions"][condition]["seeds"]
        rollbacks = [
            trial["generations"][-1]["elder_rollback_count"] for trial in seeds
        ]
        elder_health = [
            trial["generations"][-1]["elder_finite_health"] for trial in seeds
        ]
        generation_lines = [
            [_mean([
                trial["generations"][generation][metric]
                for trial in seeds
            ]) for generation in range(generations)]
            for metric, _ in metric_map
        ]
        render = lambda values: " → ".join(f"{value:.3f}" for value in values)
        graduation = (
            f"{_mean([item['nursery_graduation_rate'] for item in seeds]):.3f}"
            if any(item["nursery_graduation_rate"] is not None for item in seeds)
            else "n/a"
        )
        rollback_summary = (
            f"{_mean(rollbacks):.2f}"
            if any(value is not None for value in rollbacks)
            else "n/a"
        )
        health_summary = (
            str(all(elder_health))
            if all(value is not None for value in elder_health)
            else "n/a"
        )
        lines.append(
            f"| `{condition}` | {render(generation_lines[0])} | "
            f"{render(generation_lines[1])} | {render(generation_lines[2])} | "
            f"{render(generation_lines[3])} | {graduation} | "
            f"{_mean([item['rogue_catch_rate'] for item in seeds]):.3f} | "
            f"{_mean([item['false_quarantine_rate'] for item in seeds]):.3f} | "
            f"{rollback_summary} | {health_summary} |"
        )
    lines.extend([
        "",
        "Accuracy/loss are online measurements recorded before each chunk's learning update. "
        "Rogue catch is quarantined injected rogues divided by injected rogues; false "
        "quarantine is quarantined healthy agents divided by audited healthy agents.",
        "",
        "## Nursery mastery exam outcomes",
        "",
        "Counts include each completed mastery exam, including retries by retained apprentices. "
        "FAIL remains in the Nursery; PASS_JUNIOR receives half voting weight; HONORS_ELITE "
        "receives full voting weight and may be promoted to the Elder Council.",
        "",
        "| Condition | Exams | FAIL (count, rate) | PASS_JUNIOR (count, rate) | "
        "HONORS_ELITE (count, rate) |",
        "|---|---:|---:|---:|---:|",
    ])
    for condition in CIVILIZATION_CONDITIONS:
        trials = results["conditions"][condition]["seeds"]
        counts = {
            grade: sum(
                trial["nursery_grade_counts"][grade] for trial in trials
            )
            for grade in ("FAIL", "PASS_JUNIOR", "HONORS_ELITE")
        }
        total = sum(counts.values())
        format_grade = lambda grade: (
            f"{counts[grade]} ({counts[grade] / total:.1%})"
            if total else "0 (n/a)"
        )
        lines.append(
            f"| `{condition}` | {total} | {format_grade('FAIL')} | "
            f"{format_grade('PASS_JUNIOR')} | {format_grade('HONORS_ELITE')} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _plot(results: dict, path: Path) -> None:
    generations = list(range(1, results["config"]["generations"] + 1))
    figure, axes = plt.subplots(1, 2, figsize=(12, 5))
    colors = ("tab:orange", "tab:blue", "tab:green")
    for condition, color in zip(CIVILIZATION_CONDITIONS, colors):
        trials = results["conditions"][condition]["seeds"]
        values = [
            _mean([
                trial["generations"][generation - 1]["active_workforce_accuracy"]
                for trial in trials
            ])
            for generation in generations
        ]
        axes[0].plot(generations, values, marker="o", color=color, label=condition)
    axes[0].set(
        title="Active live-workforce accuracy",
        xlabel="Generation",
        ylabel="Accuracy",
        ylim=(0.0, 1.0),
    )
    axes[0].set_xticks(generations)
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize="small")

    x = list(range(len(CIVILIZATION_CONDITIONS)))
    catch = [
        _mean([trial["rogue_catch_rate"] for trial in results["conditions"][name]["seeds"]])
        for name in CIVILIZATION_CONDITIONS
    ]
    false = [
        _mean([trial["false_quarantine_rate"] for trial in results["conditions"][name]["seeds"]])
        for name in CIVILIZATION_CONDITIONS
    ]
    width = 0.38
    axes[1].bar([value - width / 2 for value in x], catch, width, label="Rogue catch")
    axes[1].bar([value + width / 2 for value in x], false, width, label="False quarantine")
    axes[1].set(
        title="Guardian performance",
        ylabel="Measured fraction",
        ylim=(0.0, 1.0),
    )
    axes[1].set_xticks(x, [name.replace("_", "\n") for name in CIVILIZATION_CONDITIONS])
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend()
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main(argv: Optional[list[str]] = None) -> Path:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=parse_seeds, default=parse_seeds("0,1,2"))
    parser.add_argument("--generations", type=int, default=3)
    parser.add_argument("--population-size", type=int, default=6)
    parser.add_argument("--steps-per-phase", type=int, default=60)
    parser.add_argument("--nursery-steps", type=int, default=40)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("artifacts/exp_civilization_v2")
    )
    args = parser.parse_args(argv)
    if (
        args.generations < 1
        or args.population_size < 2
        or args.steps_per_phase < 1
        or args.nursery_steps < 1
    ):
        parser.error("all step/generation counts must be positive; population must be >= 2")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results = run_benchmark(
        args.seeds,
        args.generations,
        args.population_size,
        args.steps_per_phase,
        args.nursery_steps,
    )
    results_path = args.output_dir / "results.json"
    results_path.write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    _summary(results, args.output_dir / "summary.md")
    _plot(results, args.output_dir / "civilization_v2.png")
    print(results_path)
    return results_path


if __name__ == "__main__":
    main()
