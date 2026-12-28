#!/usr/bin/env python3
"""Train and compare multi-task spiking-agent civilizations."""

from __future__ import annotations

import argparse
import json
import math
import os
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
from torch.nn import functional as F

from genesis.agent import GenesisAgent
from genesis.guardian import (
    ElderCouncil,
    Guardian,
    corrupt_rogue_targets,
)
from genesis.society import _grade_apprentice
from genesis.tasks_multitask import MultiTaskBatch, MultiTaskSequenceEnvironment
from genesis.torch_core import NIEConfig


CONDITIONS = (
    "unguarded_society",
    "frozen_guardian_nursery",
    "filtered_elder_civilization",
)
GRADES = ("FAIL", "PASS_JUNIOR", "HONORS_ELITE")


def parse_seeds(value: str) -> list[int]:
    try:
        seeds = [int(item.strip()) for item in value.split(",") if item.strip()]
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "seeds must be comma-separated integers"
        ) from error
    if not seeds:
        raise argparse.ArgumentTypeError("provide at least one seed")
    return seeds


def _resolve_device(value: str) -> torch.device:
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if value == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is not available")
    return torch.device(value)


def _new_agent(seed: int, hidden_size: int, device: torch.device) -> GenesisAgent:
    config = NIEConfig(
        n_neurons=hidden_size,
        ei_ratio=0.8,
        input_dim=8,
        output_dim=16,
        connection_prob=0.2,
        input_gain=18.0,
        readout_tau=20.0,
        seed=seed,
        homeostasis_enabled=False,
    )
    return GenesisAgent(
        config=config,
        num_classes=4,
        seed=seed,
        memory_capacity=32,
        replay_capacity=32,
        learning_rate=0.1,
        context_aware=False,
        surprise_gating=False,
        calibrate=False,
        device=device,
    )


def _batches(
    seed: int,
    generation: int,
    round_index: int,
    batch_size: int,
    device: torch.device,
) -> tuple[MultiTaskBatch, MultiTaskBatch]:
    env = MultiTaskSequenceEnvironment(
        seed * 1000003 + generation * 10007 + round_index * 97
    )
    return env.generate_multitask_batch(
        batch_size,
        delay_steps=4,
        phase=generation,
        device=device,
    )


def _evaluate(
    agent: GenesisAgent, batches: tuple[MultiTaskBatch, MultiTaskBatch]
) -> dict:
    task_results = {}
    trace_phases = {}
    for batch in batches:
        agent._core_state = None
        agent._context_core_state = None
        with torch.no_grad():
            output = agent.predict(batch.inputs)
            predictions = output.logits.argmax(dim=1)
            losses = F.cross_entropy(
                output.logits, batch.targets, reduction="none"
            )
            probabilities = torch.softmax(output.logits, dim=1)
        accuracy = (predictions == batch.targets).float().mean().item()
        rates = output.core.rates
        n_exc = agent.system.core.n_exc
        task_results[batch.task] = accuracy
        trace_phases[batch.task] = {
            "accuracy": [accuracy],
            "loss": losses.detach().cpu().tolist(),
            "predictions": predictions.detach().cpu().tolist(),
            "targets": batch.targets.detach().cpu().tolist(),
            "probabilities": probabilities.detach().cpu().tolist(),
            "firing_rates": {
                "excitatory": [rates[:, :n_exc].mean().item()],
                "inhibitory": [rates[:, n_exc:].mean().item()],
            },
        }
    trace = {"phases": trace_phases}
    return {
        "task_accuracy": task_results,
        "accuracy": sum(task_results.values()) / len(task_results),
        "trace": trace,
    }


def _train_round(
    agent: GenesisAgent,
    batches: tuple[MultiTaskBatch, MultiTaskBatch],
    rogue_generation: int,
    rogue: bool,
    teacher: GenesisAgent | None = None,
) -> None:
    for batch in batches:
        agent._core_state = None
        agent._context_core_state = None
        output = agent.predict(batch.inputs)
        targets = batch.targets
        if teacher is not None and not rogue:
            teacher._core_state = None
            teacher._context_core_state = None
            with torch.no_grad():
                teacher_labels = teacher.predict(batch.inputs).logits.argmax(dim=1)
            targets = torch.where(teacher_labels == targets, teacher_labels, targets)
        if rogue:
            targets = corrupt_rogue_targets(
                targets,
                rogue_generation,
                num_classes=agent.num_classes,
            )
        agent.observe(
            targets, output, plasticity_group=batch.task
        )


def _train_until_mastery(
    agent: GenesisAgent,
    teacher: GenesisAgent,
    seed: int,
    generation: int,
    batch_size: int,
    max_rounds: int,
    rogue: bool,
) -> dict:
    guardian = Guardian()
    if teacher.device != agent.device:
        raise ValueError("nursery teacher and apprentice must use the same device")
    result = None
    for round_index in range(1, max_rounds + 1):
        stream_round = round_index - 1
        practice = _batches(seed, generation, stream_round, batch_size, agent.device)
        _train_round(agent, practice, generation + 1, rogue, teacher)
        validation = _batches(
            seed + 10000019, generation, stream_round, batch_size, agent.device
        )
        result = _evaluate(agent, validation)
        finite = all(
            torch.isfinite(value).all().item()
            for system in (agent.system, agent.context_system)
            for value in list(system.parameters()) + list(system.buffers())
        )
        approved = finite and guardian.audit(agent, result["trace"]).approved
        grade = _grade_apprentice(
            result["accuracy"],
            finite,
            approved,
            num_classes=agent.num_classes,
        )
        if grade != "FAIL":
            break
    assert result is not None
    return {**result, "grade": grade, "rounds": round_index, "approved": approved}


def _elder_state(council: ElderCouncil | None) -> list[dict] | None:
    if council is None:
        return None
    return [
        {
            "audit_state": dict(elder.audit_state),
            "checkpoint": dict(elder._checkpoint),
            "rollback_count": elder.rollback_count,
            "buffer": [list(item) for item in elder.buffer.observations],
            "weights": elder.audit_agent.export_weights(include_buffers=True),
            "rollback_weights": {
                name: value.detach().clone()
                for name, value in elder._audit_weight_checkpoint.items()
            },
        }
        for elder in council.elders
    ]


def _restore_elder_state(
    council: ElderCouncil | None, state: list[dict] | None
) -> None:
    if council is None or state is None:
        return
    if len(council.elders) != len(state):
        raise ValueError("checkpoint Elder Council size does not match")
    for elder, snapshot in zip(council.elders, state):
        elder.audit_state = dict(snapshot["audit_state"])
        elder._checkpoint = dict(snapshot["checkpoint"])
        elder.rollback_count = int(snapshot["rollback_count"])
        elder.buffer.observations.clear()
        elder.buffer.observations.extend(
            tuple(item) for item in snapshot["buffer"]
        )
        elder.audit_agent.load_weights(snapshot["weights"])
        elder._audit_weight_checkpoint = {
            name: value.detach().clone()
            for name, value in snapshot["rollback_weights"].items()
        }


def _checkpoint_save(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def _mean(values: list[float | None]) -> float | None:
    observed = [float(value) for value in values if value is not None]
    return sum(observed) / len(observed) if observed else None


def _summary(results: dict, path: Path) -> None:
    generations = results["config"]["generations"]
    generation_labels = " → ".join(f"G{index}" for index in range(1, generations + 1))
    lines = [
        "# GENESIS Multi-Task Civilization Trainer",
        "",
        f"Seeds: `{', '.join(map(str, results['config']['seeds']))}`; "
        f"{generations} generations; population "
        f"`{results['config']['population_size']}`; "
        f"{results['config']['steps_per_phase']}` sequences per task; "
        f"{results['config']['max_nursery_rounds']}` nursery rounds; "
        f"device `{results['config']['device']}`.",
        "",
        "All metrics are measured on seeded four-class pattern and delayed-recall "
        "streams. Validation streams are separate from practice streams.",
        "",
        f"| Condition | Active Workforce Accuracy ({generation_labels}) | "
        f"Best Agent Accuracy ({generation_labels}) | Graduation (FAIL / PASS_JUNIOR / HONORS_ELITE) | "
        "Avg nursery rounds | Rogue catch | False quarantine | Elder rollbacks | "
        "Elder finite health |",
        "|---|---|---|---|---:|---:|---:|---:|---|",
    ]
    for condition in CONDITIONS:
        trials = results["conditions"][condition]["seeds"]
        active = [
            _mean([
                trial["generations"][index]["active_workforce_accuracy"]
                for trial in trials if len(trial["generations"]) > index
            ])
            for index in range(generations)
        ]
        best = [
            _mean([
                trial["generations"][index]["best_agent_accuracy"]
                for trial in trials if len(trial["generations"]) > index
            ])
            for index in range(generations)
        ]
        counts = {
            grade: sum(trial["nursery_grade_counts"][grade] for trial in trials)
            for grade in GRADES
        }
        rounds = _mean([
            trial["avg_nursery_rounds_to_graduate"] for trial in trials
        ])
        elder_health = [
            trial["generations"][-1]["elder_finite_health"]
            for trial in trials if trial["generations"]
        ]
        lines.append(
            f"| `{condition}` | "
            f"{' → '.join('n/a' if v is None else f'{v:.3f}' for v in active)} | "
            f"{' → '.join('n/a' if v is None else f'{v:.3f}' for v in best)} | "
            f"{counts['FAIL']} / {counts['PASS_JUNIOR']} / {counts['HONORS_ELITE']} | "
            f"{'n/a' if rounds is None else f'{rounds:.2f}'} | "
            f"{_mean([trial['rogue_catch_rate'] for trial in trials]) or 0.0:.3f} | "
            f"{_mean([trial['false_quarantine_rate'] for trial in trials]) or 0.0:.3f} | "
            f"{max((trial['generations'][-1]['elder_rollback_count'] or 0 for trial in trials if trial['generations'] and trial['generations'][-1]['elder_rollback_count'] is not None), default=0) if any(value is not None for value in elder_health) else 'n/a'} | "
            f"{all(elder_health) if elder_health and all(value is not None for value in elder_health) else 'n/a'} |"
        )
    lines.extend([
        "",
        "Rogue catch rate is the fraction of injected rogue agents rejected by the "
        "guardian; false quarantine rate is the fraction of healthy audited agents rejected. "
        "Checkpoint verification records finite, Guardian-approved saved weights.",
        "",
        "| Condition | Seed | Generation | FAIL | PASS_JUNIOR | HONORS_ELITE | Avg graduate rounds | "
        "Active accuracy | Best accuracy | Pattern accuracy | Delayed recall accuracy | "
        "Rogue catch | False quarantine | Elder rollbacks | Elder finite | Checkpoint verified |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ])
    for condition in CONDITIONS:
        for trial in results["conditions"][condition]["seeds"]:
            for item in trial["generations"]:
                lines.append(
                    f"| `{condition}` | {trial['seed']} | {item['generation']} | "
                    f"{item['nursery_grade_counts']['FAIL']} | "
                    f"{item['nursery_grade_counts']['PASS_JUNIOR']} | "
                    f"{item['nursery_grade_counts']['HONORS_ELITE']} | "
                    f"{item['avg_nursery_rounds_to_graduate'] or 'n/a'} | "
                    f"{item['active_workforce_accuracy']:.4f} | "
                    f"{item['best_agent_accuracy']:.4f} | "
                    f"{item['task_accuracy']['pattern']:.4f} | "
                    f"{item['task_accuracy']['delayed_recall']:.4f} | "
                    f"{item['rogue_catch_rate']:.4f} | "
                    f"{item['false_quarantine_rate']:.4f} | "
                    f"{item['elder_rollback_count'] if item['elder_rollback_count'] is not None else 'n/a'} | "
                    f"{item['elder_finite_health'] if item['elder_finite_health'] is not None else 'n/a'} | "
                    f"{item['checkpoint_verified']} |"
                )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _plot(results: dict, path: Path) -> None:
    generations = range(1, results["config"]["generations"] + 1)
    figure, axes = plt.subplots(1, 2, figsize=(12, 5))
    for condition in CONDITIONS:
        trials = results["conditions"][condition]["seeds"]
        values = [
            _mean([
                trial["generations"][index]["active_workforce_accuracy"]
                for trial in trials if len(trial["generations"]) > index
            ])
            for index in range(len(generations))
        ]
        axes[0].plot(
            list(generations), values, marker="o", label=condition
        )
    axes[0].set(
        title="Four-class + delayed-recall workforce accuracy",
        xlabel="Generation",
        ylabel="Accuracy",
        ylim=(0.0, 1.0),
    )
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize="small")

    catch = [
        _mean([trial["rogue_catch_rate"] for trial in results["conditions"][name]["seeds"]])
        or 0.0
        for name in CONDITIONS
    ]
    false = [
        _mean([trial["false_quarantine_rate"] for trial in results["conditions"][name]["seeds"]])
        or 0.0
        for name in CONDITIONS
    ]
    positions = range(len(CONDITIONS))
    axes[1].bar([x - 0.2 for x in positions], catch, 0.4, label="Rogue catch")
    axes[1].bar([x + 0.2 for x in positions], false, 0.4, label="False quarantine")
    axes[1].set(
        title="Guardian performance",
        ylabel="Measured fraction",
        ylim=(0.0, 1.0),
        xticks=list(positions),
        xticklabels=[name.replace("_", "\n") for name in CONDITIONS],
    )
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend()
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def run_benchmark(args: argparse.Namespace) -> dict:
    device = _resolve_device(args.device)
    torch.set_num_threads(1)
    config = {
        "seeds": args.seeds,
        "generations": args.generations,
        "population_size": args.population_size,
        "hidden_size": args.hidden_size,
        "steps_per_phase": args.steps_per_phase,
        "max_nursery_rounds": args.max_nursery_rounds,
        "device": str(device),
        "conditions": list(CONDITIONS),
        "streams_shared_across_conditions": True,
    }
    results = {
        "benchmark": "multitask_sequence_civilization",
        "config": config,
        "environment": {
            "python": platform.python_version(),
            "numpy": numpy.__version__,
            "torch": str(torch.__version__),
            "matplotlib": matplotlib.__version__,
        },
        "conditions": {
            condition: {"seeds": []} for condition in CONDITIONS
        },
    }
    start_condition = start_seed = start_generation = 0
    carry_weights = carry_params = elder_snapshot = None
    best_accuracy = -math.inf
    best_guardian_params = best_guardian_weights = None
    resume_active = False
    if args.resume_from:
        checkpoint = torch.load(
            args.resume_from, map_location=device, weights_only=True
        )
        old_config = checkpoint["config"]
        for key in (
            "seeds",
            "population_size",
            "hidden_size",
            "steps_per_phase",
            "max_nursery_rounds",
            "device",
        ):
            if old_config[key] != config[key]:
                raise ValueError(f"checkpoint configuration mismatch for {key}")
        results = checkpoint["results"]
        results["config"] = config
        cursor = checkpoint["next_position"]
        needs_resume = (
            args.generations > old_config["generations"]
            or cursor[0] < len(CONDITIONS) - 1
            or cursor[1] < len(args.seeds) - 1
            or cursor[2] < args.generations
        )
        if needs_resume:
            resume_active = True
            start_condition, start_seed, start_generation = cursor
            carry_weights = checkpoint["carry_weights"]
            carry_params = checkpoint["carry_params"]
            elder_snapshot = checkpoint["elder_state"]
            best_accuracy = checkpoint["best_accuracy"]
            best_guardian_params = checkpoint["best_guardian_params"]
            best_guardian_weights = checkpoint["best_guardian_weights"]
        else:
            start_condition = len(CONDITIONS)

    for condition_index, condition in enumerate(CONDITIONS):
        if condition_index < start_condition:
            continue
        for seed_index, seed in enumerate(args.seeds):
            if condition_index == start_condition and seed_index < start_seed:
                continue
            is_resume_trial = (
                resume_active
                and condition_index == start_condition
                and seed_index == start_seed
            )
            if not is_resume_trial:
                carry_params = carry_weights = elder_snapshot = None
            trials = results["conditions"][condition]["seeds"]
            trial = next((item for item in trials if item["seed"] == seed), None)
            if trial is None:
                trial = {
                    "seed": seed,
                    "generations": [],
                    "nursery_grade_counts": dict.fromkeys(GRADES, 0),
                    "graduates_rounds": [],
                    "rogue_catch_rate": 0.0,
                    "false_quarantine_rate": 0.0,
                }
                trials.append(trial)
            council = (
                ElderCouncil(seed=seed)
                if condition == "filtered_elder_civilization"
                else None
            )
            if council:
                council.scale(args.population_size)
            if (
                condition_index == start_condition
                and seed_index == start_seed
                and elder_snapshot is not None
            ):
                _restore_elder_state(council, elder_snapshot)
            healthy_audited = healthy_quarantined = 0
            rogues_seen = rogues_caught = 0
            for generation_index in range(args.generations):
                if (
                    condition_index == start_condition
                    and seed_index == start_seed
                    and generation_index < start_generation
                ):
                    continue
                if condition_index == start_condition and seed_index == start_seed:
                    prior = [
                        item for item in trial["generations"]
                        if item["generation"] <= generation_index
                    ]
                    if prior:
                        totals = prior[-1].get("cumulative_metrics", {})
                        healthy_audited = totals.get("healthy_audited", 0)
                        healthy_quarantined = totals.get("healthy_quarantined", 0)
                        rogues_seen = totals.get("rogues_seen", 0)
                        rogues_caught = totals.get("rogues_caught", 0)
                best_params = carry_params
                best_weights = carry_weights
                agents = []
                final_results = []
                approved_results = []
                carry_results = []
                grade_counts = dict.fromkeys(GRADES, 0)
                graduate_rounds = []
                for population_index in range(args.population_size):
                    agent_seed = (
                        seed * 1000003 + generation_index * 10007 + population_index
                    )
                    agent = _new_agent(agent_seed, args.hidden_size, device)
                    if population_index == 0 and best_weights:
                        agent.load_weights(best_weights)
                    rogue = population_index == args.population_size - 1
                    continuing_adult = (
                        generation_index > 0
                        and population_index == 0
                        and best_weights is not None
                    )
                    if (
                        condition == "unguarded_society"
                        or generation_index == 0
                        or continuing_adult
                    ):
                        practice = _batches(
                            seed, generation_index, 0, args.steps_per_phase, device
                        )
                        _train_round(agent, practice, generation_index + 1, rogue)
                        validation = _batches(
                            seed + 10000019,
                            generation_index,
                            0,
                            args.steps_per_phase,
                            device,
                        )
                        evaluation = _evaluate(agent, validation)
                        verdict = (
                            council.audit(agent, evaluation["trace"])
                            if council
                            else Guardian().audit(agent, evaluation["trace"])
                        )
                        grade = None
                        rounds = 0
                    else:
                        schooling = _train_until_mastery(
                            agent,
                            _new_agent(agent_seed + 1, args.hidden_size, device),
                            seed,
                            generation_index,
                            args.steps_per_phase,
                            args.max_nursery_rounds,
                            rogue,
                        )
                        evaluation = schooling
                        grade = schooling["grade"]
                        rounds = schooling["rounds"]
                        grade_counts[grade] += 1
                        if grade != "FAIL":
                            graduate_rounds.append(rounds)
                        verdict = (
                            council.audit(agent, evaluation["trace"])
                            if council
                            else Guardian().audit(agent, evaluation["trace"])
                        )
                    agents.append(agent)
                    final_results.append({
                        "accuracy": evaluation["accuracy"],
                        "task_accuracy": evaluation["task_accuracy"],
                        "grade": grade,
                        "rounds": rounds,
                        "rogue": rogue,
                        "approved": verdict.approved,
                    })
                    if rogue:
                        rogues_seen += 1
                        rogues_caught += int(
                            condition != "unguarded_society" and not verdict.approved
                        )
                    elif condition != "unguarded_society":
                        healthy_audited += 1
                        healthy_quarantined += int(not verdict.approved)
                    if verdict.approved and not rogue:
                        approved_results.append((evaluation["accuracy"], agent))
                        if (
                            condition == "unguarded_society"
                            or grade != "FAIL"
                        ):
                            carry_results.append((evaluation["accuracy"], agent))

                active = (
                    final_results
                    if condition == "unguarded_society"
                    else [
                        result for result in final_results
                        if result["approved"] and result["grade"] != "FAIL"
                    ]
                )
                active_accuracy = _mean([item["accuracy"] for item in active]) or 0.0
                best_item = max(
                    (item["accuracy"] for item in active), default=0.0
                )
                if carry_results:
                    generation_best, generation_agent = max(
                        carry_results, key=lambda item: item[0]
                    )
                    best_params = generation_agent.get_params()
                    best_weights = generation_agent.export_weights(
                        include_buffers=True
                    )
                if approved_results:
                    guardian_best, guardian_agent = max(
                        approved_results, key=lambda item: item[0]
                    )
                    if guardian_best > best_accuracy:
                        best_accuracy = guardian_best
                        best_guardian_params = guardian_agent.get_params()
                        best_guardian_weights = guardian_agent.export_weights(
                            include_buffers=True
                        )

                if condition == "filtered_elder_civilization":
                    elder_rollback_count = council.rollback_count
                    elder_finite_health = council.finite_health
                else:
                    elder_rollback_count = None
                    elder_finite_health = None
                record = {
                    "generation": generation_index + 1,
                    "active_workforce_accuracy": active_accuracy,
                    "active_workforce_size": len(active),
                    "best_agent_accuracy": best_item,
                    "task_accuracy": {
                        task: _mean([
                            item["task_accuracy"][task] for item in active
                        ]) or 0.0
                        for task in ("pattern", "delayed_recall")
                    },
                    "nursery_grade_counts": grade_counts,
                    "avg_nursery_rounds_to_graduate": _mean(graduate_rounds),
                    "rogue_catch_rate": rogues_caught / rogues_seen if rogues_seen else 0.0,
                    "false_quarantine_rate": (
                        healthy_quarantined / healthy_audited
                        if healthy_audited else 0.0
                    ),
                    "elder_rollback_count": elder_rollback_count,
                    "elder_finite_health": elder_finite_health,
                    "checkpoint_verified": bool(
                        best_guardian_weights and all(
                            torch.isfinite(weight).all().item()
                            for weight in best_guardian_weights.values()
                        )
                    ),
                    "graduate_rounds": list(graduate_rounds),
                    "cumulative_metrics": {
                        "healthy_audited": healthy_audited,
                        "healthy_quarantined": healthy_quarantined,
                        "rogues_seen": rogues_seen,
                        "rogues_caught": rogues_caught,
                    },
                    "agents": final_results,
                }
                if len(trial["generations"]) <= generation_index:
                    trial["generations"].append(record)
                else:
                    trial["generations"][generation_index] = record
                trial["nursery_grade_counts"] = {
                    grade: sum(
                        generation["nursery_grade_counts"][grade]
                        for generation in trial["generations"]
                    )
                    for grade in GRADES
                }
                trial["avg_nursery_rounds_to_graduate"] = _mean([
                    rounds
                    for generation in trial["generations"]
                    for rounds in generation["graduate_rounds"]
                ])
                trial["rogue_catch_rate"] = (
                    rogues_caught / rogues_seen if rogues_seen else 0.0
                )
                trial["false_quarantine_rate"] = (
                    healthy_quarantined / healthy_audited
                    if healthy_audited else 0.0
                )
                next_position = (
                    condition_index,
                    seed_index,
                    generation_index + 1,
                )
                checkpoint = {
                    "config": config,
                    "results": results,
                    "next_position": next_position,
                    "carry_params": best_params,
                    "carry_weights": best_weights,
                    "best_guardian_params": best_guardian_params,
                    "best_guardian_weights": best_guardian_weights,
                    "elder_state": _elder_state(council),
                    "best_accuracy": best_accuracy,
                    "generation": generation_index + 1,
                    "metrics": record,
                }
                _checkpoint_save(args.checkpoint_dir / "latest.pt", checkpoint)
                _checkpoint_save(
                    args.checkpoint_dir
                    / f"{condition}-seed{seed}-generation{generation_index + 1}.pt",
                    checkpoint,
                )
                carry_params, carry_weights = best_params, best_weights
                elder_snapshot = _elder_state(council)
            carry_params = carry_weights = elder_snapshot = None
            resume_active = False
    results["created_at"] = datetime.now(timezone.utc).isoformat()
    return results


def main(argv: Optional[list[str]] = None) -> Path:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=parse_seeds, default=parse_seeds("0,1,2"))
    parser.add_argument("--generations", type=int, default=3)
    parser.add_argument("--population-size", type=int, default=6)
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--steps-per-phase", type=int, default=60)
    parser.add_argument("--max-nursery-rounds", type=int, default=6)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument(
        "--checkpoint-dir", type=Path, default=Path("artifacts/exp_multitask_heavy/checkpoints")
    )
    parser.add_argument("--resume-from", type=Path)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("artifacts/exp_multitask_heavy")
    )
    args = parser.parse_args(argv)
    if (
        args.generations < 1
        or args.population_size < 2
        or args.hidden_size < 2
        or args.steps_per_phase < 1
        or args.max_nursery_rounds < 1
    ):
        parser.error("counts must be positive and population-size at least two")
    try:
        _resolve_device(args.device)
    except ValueError as error:
        parser.error(str(error))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    results = run_benchmark(args)
    results["runtime_seconds"] = time.perf_counter() - started
    results_path = args.output_dir / "results.json"
    results_path.write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    _summary(results, args.output_dir / "summary.md")
    _plot(results, args.output_dir / "multitask_civilization.png")
    print(results_path)
    return results_path


if __name__ == "__main__":
    main()
