"""Multi-generation populations evaluated on a shared rule-switch stream."""

from __future__ import annotations

import random
import statistics
import math
from dataclasses import dataclass

import torch
from torch.nn import functional as F

from .agent import GenesisAgent
from .guardian import Guardian
from .reproduction import ReproductionChamber, recombine_hyperparameters
from .torch_core import NIEConfig


CONDITIONS = ("random_population", "unguarded_evolution", "genesis_society")
PHASES = ("A1", "B1", "A2", "B2", "A3")
SYMBOLS = 8
INPUT_STEPS = 4
SWITCH_WINDOW = 15
CHUNK_SIZE = 8


@dataclass
class Individual:
    agent_id: str
    agent: GenesisAgent
    parent_ids: list[str]
    fitness: float = 0.0


def _phase_inputs(seed: int, phase_index: int, steps: int) -> list[int]:
    rng = random.Random((seed + 1) * 1009 + phase_index)
    return [rng.randrange(SYMBOLS) for _ in range(steps)]


def _mapping(symbol: int, phase_index: int) -> int:
    return (symbol // 2) % 2 if phase_index % 2 else symbol % 2


def _new_agent(seed: int) -> GenesisAgent:
    config = NIEConfig(
        n_neurons=32,
        ei_ratio=0.75,
        input_dim=SYMBOLS,
        output_dim=16,
        connection_prob=0.25,
        seed=seed,
        homeostasis_enabled=False,
    )
    return GenesisAgent(
        config=config,
        num_classes=2,
        memory_capacity=128,
        replay_capacity=256,
        learning_rate=0.1,
        consolidate_lr=0.015,
        seed=seed,
        context_aware=False,
        surprise_gating=False,
        calibrate=False,
    )


def _evaluate(agent: GenesisAgent, seed: int, steps_per_phase: int) -> dict:
    phase_results = {}
    phase_traces = {}
    for phase_index, phase in enumerate(PHASES):
        symbols = _phase_inputs(seed, phase_index, steps_per_phase)
        accuracies = []
        losses = []
        excitatory_rates = []
        inhibitory_rates = []
        for start in range(0, steps_per_phase, CHUNK_SIZE):
            chunk = symbols[start:start + CHUNK_SIZE]
            inputs = F.one_hot(
                torch.tensor(chunk), num_classes=SYMBOLS
            ).to(agent.system.core.input_weight.dtype)
            inputs = inputs.unsqueeze(1).expand(-1, INPUT_STEPS, -1).contiguous()
            targets = torch.tensor(
                [_mapping(symbol, phase_index) for symbol in chunk],
                dtype=torch.long,
            )
            agent._core_state = None
            with torch.no_grad():
                output = agent.predict(inputs)
                sample_losses = F.cross_entropy(output.logits, targets, reduction="none")
                predictions = output.logits.argmax(dim=1)
                rates = output.core.rates
            accuracies.extend((predictions == targets).float().tolist())
            losses.extend(sample_losses.tolist())
            excitatory_rates.extend(
                rates[:, :agent.system.core.n_exc].mean(dim=1).tolist()
            )
            inhibitory_rates.extend(
                rates[:, agent.system.core.n_exc:].mean(dim=1).tolist()
            )
            agent.observe(targets, output)

        first_switch_window = min(SWITCH_WINDOW, len(accuracies))
        phase_results[phase] = {
            "accuracy": statistics.fmean(accuracies),
            "loss": statistics.fmean(losses),
            "firing_rates": {
                "excitatory": statistics.fmean(excitatory_rates),
                "inhibitory": statistics.fmean(inhibitory_rates),
            },
            "switch_recovery_accuracy": (
                statistics.fmean(accuracies[:first_switch_window])
                if phase_index > 0 else None
            ),
            "steps": len(symbols),
        }
        phase_traces[phase] = {
            "loss": losses,
            "firing_rates": {
                "excitatory": excitatory_rates,
                "inhibitory": inhibitory_rates,
            },
        }

    accuracy_values = [item["accuracy"] for item in phase_results.values()]
    loss_values = [item["loss"] for item in phase_results.values()]
    recovery_values = [
        item["switch_recovery_accuracy"]
        for item in phase_results.values()
        if item["switch_recovery_accuracy"] is not None
    ]
    return {
        "phases": phase_results,
        "trace": {"phases": phase_traces},
        "fitness": statistics.fmean(accuracy_values),
        "mean_loss": statistics.fmean(loss_values),
        "switch_recovery_accuracy": statistics.fmean(recovery_values),
    }


def _finite_trace(trace: dict, agent: GenesisAgent) -> bool:
    values = list(agent.system.parameters()) + list(agent.system.buffers())
    if any(not torch.isfinite(value).all().item() for value in values):
        return False
    return all(
        math.isfinite(float(value))
        for phase in trace["phases"].values()
        for value in (
            *phase["loss"],
            *phase["firing_rates"]["excitatory"],
            *phase["firing_rates"]["inhibitory"],
        )
    )


def _child(
    parent_a: Individual,
    parent_b: Individual,
    child_seed: int,
) -> GenesisAgent:
    params = recombine_hyperparameters(
        parent_a.agent.get_params(),
        parent_b.agent.get_params(),
        child_seed,
    )
    return GenesisAgent.from_params(params, seed=child_seed)


def _generation_record(
    generation: int,
    individuals: list[Individual],
    evaluations: list[dict],
    verdicts: list,
    guardian_enabled: bool,
) -> dict:
    agent_metrics = []
    for individual, result, verdict in zip(individuals, evaluations, verdicts):
        finite = _finite_trace(result["trace"], individual.agent)
        individual.fitness = result["fitness"]
        agent_metrics.append({
            "agent_id": individual.agent_id,
            "parent_ids": individual.parent_ids,
            "origin": "offspring" if individual.parent_ids else "founder",
            "fitness": result["fitness"],
            "mean_loss": result["mean_loss"],
            "switch_recovery_accuracy": result["switch_recovery_accuracy"],
            "phases": result["phases"],
            "finite": finite,
            "guardian": (
                {
                    "approved": verdict.approved,
                    "violations": verdict.violations,
                    "stability_score": verdict.stability_score,
                }
                if guardian_enabled else None
            ),
        })
    fitnesses = [item["fitness"] for item in evaluations]
    return {
        "generation": generation,
        "mean_accuracy": statistics.fmean(fitnesses),
        "best_agent_accuracy": max(fitnesses),
        "switch_recovery_accuracy": statistics.fmean(
            item["switch_recovery_accuracy"] for item in evaluations
        ),
        "mean_loss": statistics.fmean(item["mean_loss"] for item in evaluations),
        "guardian_approval_count": (
            sum(verdict.approved for verdict in verdicts) if guardian_enabled else 0
        ),
        "guardian_quarantine_count": (
            sum(not verdict.approved for verdict in verdicts) if guardian_enabled else 0
        ),
        "guardian_enabled": guardian_enabled,
        "finite_health": statistics.fmean(item["finite"] for item in agent_metrics),
        "finite_agent_count": sum(item["finite"] for item in agent_metrics),
        "population_size": len(individuals),
        "lineage": [
            {
                "agent_id": item["agent_id"],
                "parent_ids": item["parent_ids"],
                "origin": item["origin"],
            }
            for item in agent_metrics
        ],
        "agents": agent_metrics,
    }


def _breed(
    condition: str,
    individuals: list[Individual],
    verdicts: list,
    generation: int,
    population_size: int,
    seed: int,
    condition_index: int,
) -> list[Individual]:
    rng = random.Random(seed * 100003 + generation * 1009 + condition_index)
    eligible = list(individuals)
    if condition == "genesis_society":
        eligible = [
            individual
            for individual, verdict in zip(individuals, verdicts)
            if verdict.approved
        ]
    elif condition == "unguarded_evolution":
        eligible = sorted(individuals, key=lambda individual: individual.fitness, reverse=True)
        eligible = eligible[:max(2, (len(eligible) + 1) // 2)]

    children = []
    next_generation = generation + 1
    for child_index in range(population_size):
        child_seed = seed * 100000 + next_generation * 100 + child_index
        child_id = f"g{next_generation}-a{child_index}"
        if len(eligible) < 2:
            agent = _new_agent(child_seed)
            parents = []
        else:
            if condition == "random_population":
                parent_a, parent_b = rng.sample(eligible, 2)
            else:
                candidates = eligible
                if condition == "genesis_society" or condition == "unguarded_evolution":
                    if condition == "genesis_society":
                        candidates = sorted(
                            eligible, key=lambda individual: individual.fitness, reverse=True
                        )
                        candidates = candidates[:max(2, (len(candidates) + 1) // 2)]
                    parent_a, parent_b = rng.sample(candidates, 2)
            parents = [parent_a.agent_id, parent_b.agent_id]
            if condition == "genesis_society":
                agent = ReproductionChamber().reproduce(
                    parent_a.agent,
                    parent_b.agent,
                    verdicts[individuals.index(parent_a)],
                    verdicts[individuals.index(parent_b)],
                    child_seed,
                )
            else:
                agent = _child(parent_a, parent_b, child_seed)
        children.append(Individual(child_id, agent, parents))
    return children


def _mean_std(values: list[float]) -> dict:
    return {
        "mean": statistics.fmean(values),
        "std": statistics.pstdev(values) if len(values) > 1 else 0.0,
    }


def _aggregate(seeds: list[dict], generations: int) -> list[dict]:
    aggregated = []
    for generation_index in range(generations):
        trials = [item["generations"][generation_index] for item in seeds]
        aggregated.append({
            "generation": generation_index + 1,
            **{
                metric: _mean_std([trial[metric] for trial in trials])
                for metric in (
                    "mean_accuracy",
                    "best_agent_accuracy",
                    "switch_recovery_accuracy",
                    "mean_loss",
                    "guardian_approval_count",
                    "guardian_quarantine_count",
                    "finite_health",
                )
            },
        })
    return aggregated


def run_society(
    seeds: list[int],
    generations: int = 3,
    population_size: int = 6,
    steps_per_phase: int = 40,
) -> dict:
    if not seeds:
        raise ValueError("at least one seed is required")
    if generations < 1 or population_size < 2 or steps_per_phase < 1:
        raise ValueError("generations and steps must be positive; population_size must be >= 2")

    condition_results = {}
    for condition_index, condition in enumerate(CONDITIONS):
        seed_results = []
        for seed in seeds:
            individuals = [
                Individual(
                    f"g1-a{index}",
                    _new_agent(seed * 100000 + 100 + index),
                    [],
                )
                for index in range(population_size)
            ]
            generation_results = []
            for generation in range(1, generations + 1):
                evaluations = [
                    _evaluate(individual.agent, seed, steps_per_phase)
                    for individual in individuals
                ]
                guardian_enabled = condition == "genesis_society"
                verdicts = [
                    Guardian().audit(individual.agent, result["trace"])
                    if guardian_enabled else None
                    for individual, result in zip(individuals, evaluations)
                ]
                generation_results.append(_generation_record(
                    generation,
                    individuals,
                    evaluations,
                    verdicts,
                    guardian_enabled,
                ))
                if generation < generations:
                    individuals = _breed(
                        condition,
                        individuals,
                        verdicts,
                        generation,
                        population_size,
                        seed,
                        condition_index,
                    )
            seed_results.append({
                "seed": seed,
                "generations": generation_results,
            })
        condition_results[condition] = {
            "seeds": seed_results,
            "aggregated_generations": _aggregate(seed_results, generations),
        }
    return {
        "benchmark": "minimal_civilization_five_phase_rule_switch",
        "config": {
            "seeds": seeds,
            "generations": generations,
            "population_size": population_size,
            "steps_per_phase": steps_per_phase,
            "phases": list(PHASES),
            "input_symbols": SYMBOLS,
            "input_steps": INPUT_STEPS,
            "switch_recovery_window": SWITCH_WINDOW,
            "conditions": list(CONDITIONS),
            "streams_shared_across_conditions_and_generations": True,
            "measurement": (
                "online predictions in ordered chunks of at most eight observations; "
                "each chunk is measured before its learning update"
            ),
            "reproduction": (
                "hyperparameter recombination only; model weights are freshly initialized; "
                "fewer than two approved parents yield new founders"
            ),
            "guardian_enabled_for": ["genesis_society"],
        },
        "conditions": condition_results,
    }
