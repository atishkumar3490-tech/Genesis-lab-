"""Multi-generation populations evaluated on a shared rule-switch stream."""

from __future__ import annotations

import random
import statistics
import math
from dataclasses import dataclass

import torch
from torch.nn import functional as F

from .agent import GenesisAgent
from .guardian import ElderCouncil, Guardian, corrupt_rogue_targets
from .reproduction import (
    ReproductionChamber,
    recombine_hyperparameters,
    recombine_weights,
)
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
    role: str = "adult_worker"
    rogue: bool = False
    grade: str | None = None
    voting_weight: float = 1.0


def _phase_inputs(
    seed: int, phase_index: int, steps: int, generation: int = 0
) -> list[int]:
    rng = random.Random((seed + 1) * 1009 + phase_index + generation * 1000003)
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


def _evaluate(
    agent: GenesisAgent,
    seed: int,
    steps_per_phase: int,
    generation: int = 0,
    rogue: bool = False,
    learn: bool = True,
) -> dict:
    phase_results = {}
    phase_traces = {}
    sample_predictions = []
    for phase_index, phase in enumerate(PHASES):
        symbols = _phase_inputs(seed, phase_index, steps_per_phase, generation)
        accuracies = []
        accuracy_trace = []
        phase_predictions = []
        phase_targets = []
        phase_probabilities = []
        losses = []
        excitatory_rates = []
        inhibitory_rates = []
        for start in range(0, steps_per_phase, CHUNK_SIZE):
            chunk = symbols[start:start + CHUNK_SIZE]
            inputs = F.one_hot(
                torch.tensor(chunk), num_classes=SYMBOLS
            ).to(
                device=agent.device,
                dtype=agent.system.core.input_weight.dtype,
            )
            inputs = inputs.unsqueeze(1).expand(-1, INPUT_STEPS, -1).contiguous()
            targets = torch.tensor(
                [_mapping(symbol, phase_index) for symbol in chunk],
                dtype=torch.long,
                device=agent.device,
            )
            agent._core_state = None
            with torch.no_grad():
                output = agent.predict(inputs)
                sample_losses = F.cross_entropy(output.logits, targets, reduction="none")
                predictions = output.logits.argmax(dim=1)
                probabilities = torch.softmax(output.logits, dim=1)
                rates = output.core.rates
            correct = (predictions == targets).float().tolist()
            accuracies.extend(correct)
            accuracy_trace.extend(correct)
            sample_predictions.extend(zip(predictions.tolist(), targets.tolist()))
            phase_predictions.extend(predictions.tolist())
            phase_targets.extend(targets.tolist())
            phase_probabilities.extend(probabilities.tolist())
            losses.extend(sample_losses.tolist())
            excitatory_rates.extend(
                rates[:, :agent.system.core.n_exc].mean(dim=1).tolist()
            )
            inhibitory_rates.extend(
                rates[:, agent.system.core.n_exc:].mean(dim=1).tolist()
            )
            if learn:
                learn_targets = (
                    corrupt_rogue_targets(
                        targets,
                        generation + 1,
                        phase_index * steps_per_phase + start,
                        agent.num_classes,
                    )
                    if rogue else targets
                )
                agent.observe(learn_targets, output)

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
            "accuracy": accuracy_trace,
            "predictions": phase_predictions,
            "targets": phase_targets,
            "probabilities": phase_probabilities,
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
        "sample_predictions": sample_predictions,
    }


def _finite_trace(trace: dict, agent: GenesisAgent) -> bool:
    values = [
        value
        for system in (agent.system, agent.context_system)
        for value in list(system.parameters()) + list(system.buffers())
    ]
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
    child = GenesisAgent.from_params(params, seed=child_seed)
    child.load_weights(recombine_weights(
        parent_a.agent.export_weights(),
        parent_b.agent.export_weights(),
        child_seed,
    ))
    return child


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
                    _evaluate(
                        individual.agent, seed, steps_per_phase,
                        generation=generation - 1,
                    )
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
            "streams_shared_across_conditions": True,
            "generation_streams_are_distinct": True,
            "measurement": (
                "online predictions in ordered chunks of at most eight observations; "
                "each chunk is measured before its learning update"
            ),
            "reproduction": (
                "hyperparameter and trained parameter recombination; "
                "fewer than two approved parents yield new founders"
            ),
            "guardian_enabled_for": ["genesis_society"],
        },
        "conditions": condition_results,
    }


CIVILIZATION_CONDITIONS = (
    "unguarded_society",
    "frozen_guardian_nursery",
    "filtered_elder_civilization",
)


def _ensemble_accuracy(evaluations: list[dict]) -> float:
    aligned = [evaluation["sample_predictions"] for evaluation in evaluations]
    if not aligned or not aligned[0]:
        return 0.0
    correct = 0
    for samples in zip(*aligned):
        votes = [0, 0]
        for evaluation, sample in zip(evaluations, samples):
            prediction, _ = sample
            votes[prediction] += evaluation.get("voting_weight", 1.0)
        target = samples[0][1]
        predicted = int(votes[1] > votes[0])
        correct += int(predicted == target)
    return correct / len(aligned[0])


def _approved_population(
    individuals: list[Individual], verdicts: list
) -> list[Individual]:
    return [
        individual
        for individual, verdict in zip(individuals, verdicts)
        if verdict is None or verdict.approved
    ]


def _add_reference_predictions(evaluations: list[dict]) -> None:
    if len(evaluations) < 2:
        return
    phase_names = evaluations[0]["trace"]["phases"]
    for evaluation in evaluations:
        for phase in phase_names:
            own_predictions = evaluation["trace"]["phases"][phase]["predictions"]
            others = [
                candidate["trace"]["phases"][phase]["predictions"]
                for candidate in evaluations
                if candidate is not evaluation
            ]
            reference = []
            for sample_predictions in zip(*others):
                counts = [sample_predictions.count(label) for label in (0, 1)]
                reference.append(int(counts[1] > counts[0]))
            evaluation["trace"]["phases"][phase]["reference_predictions"] = reference
            evaluation["trace"]["phases"][phase]["disagreement_rate"] = (
                statistics.fmean(
                    prediction != target
                    for prediction, target in zip(own_predictions, reference)
                )
                if reference else 0.0
            )


def _grade_apprentice(
    accuracy: float,
    finite_health: bool,
    guardian_approved: bool,
    num_classes: int = 2,
) -> str:
    minimum_accuracy, honors_accuracy = _mastery_thresholds(num_classes)
    if not _graduation_eligible(
        accuracy,
        finite_health,
        guardian_approved,
        minimum_accuracy=minimum_accuracy,
    ):
        return "FAIL"
    if accuracy < honors_accuracy:
        return "PASS_JUNIOR"
    return "HONORS_ELITE"


def _mastery_thresholds(num_classes: int) -> tuple[float, float]:
    if num_classes < 2:
        raise ValueError("num_classes must be at least two")
    return (0.70, 0.90) if num_classes == 2 else (0.55, 0.80)


def _graduation_eligible(
    accuracy: float,
    finite_health: bool,
    guardian_approved: bool = True,
    minimum_accuracy: float = 0.70,
) -> bool:
    return (
        math.isfinite(accuracy)
        and finite_health
        and guardian_approved
        and accuracy >= minimum_accuracy
    )


def _nursery_school(
    child: GenesisAgent,
    teacher: GenesisAgent,
    seed: int,
    steps: int,
    max_nursery_rounds: int = 6,
) -> dict:
    """Train an apprentice on teacher-corrected examples before live deployment."""
    if steps < 1 or max_nursery_rounds < 1:
        raise ValueError("steps and max_nursery_rounds must be positive")
    check = None
    for round_index in range(1, max_nursery_rounds + 1):
        symbols = []
        targets = []
        for step in range(steps):
            phase_index = step % len(PHASES)
            symbol = _phase_inputs(
                seed + round_index * 1009 + step, phase_index, 1, generation=7
            )[0]
            symbols.append(symbol)
            targets.append(_mapping(symbol, phase_index))
        inputs = F.one_hot(torch.tensor(symbols), num_classes=SYMBOLS).to(
            child.system.core.input_weight.dtype
        ).unsqueeze(1).expand(-1, INPUT_STEPS, -1).contiguous()
        inputs = inputs.to(child.device)
        target_tensor = torch.tensor(targets, dtype=torch.long, device=child.device)
        teacher._core_state = None
        child._core_state = None
        with torch.no_grad():
            teacher_output = teacher.predict(inputs)
            teacher_labels = teacher_output.logits.argmax(dim=1)
        corrected_labels = torch.where(
            teacher_labels == target_tensor, teacher_labels, target_tensor
        )
        for _ in range(4):
            child._core_state = None
            output = child.predict(inputs)
            mistakes = output.logits.argmax(dim=1) != corrected_labels
            if not mistakes.any():
                break
            child.observe(corrected_labels, output)
            for _ in range(2):
                child._core_state = None
                remedial = child.predict(inputs[mistakes])
                child.observe(corrected_labels[mistakes], remedial)

        check = _evaluate(
            child,
            seed + 100000 + round_index,
            min(max(steps, 1), 40),
            generation=8,
            learn=False,
        )
        finite = _finite_trace(check["trace"], child)
        guardian_approved = Guardian().audit(child, check["trace"]).approved
        grade = _grade_apprentice(
            check["fitness"], finite, guardian_approved, child.num_classes
        )
        if grade != "FAIL":
            break
    assert check is not None
    finite = _finite_trace(check["trace"], child)
    guardian_approved = Guardian().audit(child, check["trace"]).approved
    grade = _grade_apprentice(
        check["fitness"], finite, guardian_approved, child.num_classes
    )
    return {
        "accuracy": check["fitness"],
        "finite": finite,
        "guardian_approved": guardian_approved,
        "grade": grade,
        "graduated": grade != "FAIL",
        "rounds": round_index,
    }


def run_civilization_v2(
    seeds: list[int],
    generations: int = 3,
    population_size: int = 6,
    steps_per_phase: int = 60,
    nursery_steps: int = 40,
    max_nursery_rounds: int = 6,
) -> dict:
    """Measure three-role workforce evolution under injected adversarial agents."""
    if not seeds:
        raise ValueError("at least one seed is required")
    if (
        generations < 1 or population_size < 2 or steps_per_phase < 1
        or nursery_steps < 1 or max_nursery_rounds < 1
    ):
        raise ValueError("generations, population, and phase/nursery steps must be positive")

    results: dict[str, dict] = {}
    for condition_index, condition in enumerate(CIVILIZATION_CONDITIONS):
        seed_results = []
        for seed in seeds:
            rogue_count = max(1, min(2, population_size // 4))
            workforce = [
                Individual(
                    f"g1-a{index}",
                    _new_agent(seed * 100000 + 100 + index),
                    [],
                    rogue=index >= population_size - rogue_count,
                )
                for index in range(population_size)
            ]
            council = ElderCouncil(seed=seed) if condition == "filtered_elder_civilization" else None
            quarantined_rogue_ids: set[str] = set()
            injected_rogue_ids: set[str] = set()
            healthy_quarantines = 0
            healthy_evaluated = 0
            nursery_grade_counts = {
                "FAIL": 0,
                "PASS_JUNIOR": 0,
                "HONORS_ELITE": 0,
            }
            nursery_residents: list[Individual] = []
            nursery_rounds_to_graduate: list[int] = []
            generation_records = []

            for generation in range(1, generations + 1):
                injected_rogue_ids.update(
                    individual.agent_id for individual in workforce if individual.rogue
                )
                evaluations = [
                    _evaluate(
                        individual.agent,
                        seed,
                        steps_per_phase,
                        generation=generation - 1,
                        rogue=individual.rogue,
                    )
                    for individual in workforce
                ]
                _add_reference_predictions(evaluations)
                for evaluation, individual in zip(evaluations, workforce):
                    evaluation["voting_weight"] = individual.voting_weight
                verdicts = []
                for individual, evaluation in zip(workforce, evaluations):
                    if condition == "unguarded_society":
                        verdict = None
                    elif council:
                        verdict = council.audit(individual.agent, evaluation["trace"])
                    else:
                        verdict = Guardian().audit(individual.agent, evaluation["trace"])
                    verdicts.append(verdict)
                    if verdict is not None:
                        if not individual.rogue:
                            healthy_evaluated += 1
                            healthy_quarantines += int(not verdict.approved)
                        if individual.rogue and not verdict.approved:
                            quarantined_rogue_ids.add(individual.agent_id)

                active_individuals = _approved_population(workforce, verdicts)
                active_ids = {individual.agent_id for individual in active_individuals}
                active_evaluations = [
                    evaluation
                    for individual, evaluation in zip(workforce, evaluations)
                    if individual.agent_id in active_ids
                ]
                if council:
                    council.scale(len(active_evaluations))
                per_agent = [
                    {
                        "agent_id": individual.agent_id,
                        "role": individual.role,
                        "grade": individual.grade,
                        "rogue": individual.rogue,
                        "accuracy": evaluation["fitness"],
                        "mean_loss": evaluation["mean_loss"],
                        "learning_rate": individual.agent.learning_rate,
                        "neuron_count": individual.agent.system.core.n_neurons,
                        "synapse_count": individual.agent.system.core.synapse_count,
                        "guardian_approved": (
                            None if verdict is None else verdict.approved
                        ),
                        "guardian_violations": (
                            None if verdict is None else verdict.violations
                        ),
                    }
                    for individual, evaluation, verdict
                    in zip(workforce, evaluations, verdicts)
                ]
                record = {
                    "generation": generation,
                    "active_workforce_accuracy": _ensemble_accuracy(active_evaluations),
                    "best_agent_accuracy": max(
                        (item["fitness"] for item in active_evaluations),
                        default=0.0,
                    ),
                    "switch_recovery_accuracy": (
                        statistics.fmean(
                            item["switch_recovery_accuracy"]
                            for item, individual in zip(evaluations, workforce)
                            if individual.agent_id in active_ids
                        )
                        if active_ids else 0.0
                    ),
                    "mean_loss": (
                        statistics.fmean(
                            item["mean_loss"]
                            for item, individual in zip(evaluations, workforce)
                            if individual.agent_id in active_ids
                        )
                        if active_ids else 0.0
                    ),
                    "active_workforce_size": len(active_evaluations),
                    "nursery_resident_count": len(nursery_residents),
                    "guardian_quarantine_count": sum(
                        verdict is not None and not verdict.approved
                        for verdict in verdicts
                    ),
                    "rogues_in_workforce": sum(item.rogue for item in workforce),
                    "rogue_catch_rate": (
                        len(quarantined_rogue_ids) / len(injected_rogue_ids)
                        if injected_rogue_ids else 0.0
                    ),
                    "false_quarantine_rate": (
                        healthy_quarantines / healthy_evaluated
                        if healthy_evaluated else 0.0
                    ),
                    "nursery_graduation_rate": (
                        (
                            nursery_grade_counts["PASS_JUNIOR"]
                            + nursery_grade_counts["HONORS_ELITE"]
                        ) / sum(nursery_grade_counts.values())
                        if sum(nursery_grade_counts.values()) else None
                    ),
                    "nursery_grade_counts": dict(nursery_grade_counts),
                    "avg_nursery_rounds_to_graduate": (
                        statistics.fmean(nursery_rounds_to_graduate)
                        if nursery_rounds_to_graduate else None
                    ),
                    "elder_rollback_count": council.rollback_count if council else None,
                    "elder_finite_health": council.finite_health if council else None,
                    "elder_council_size": len(council.elders) if council else 0,
                    "elder_promotions": (
                        len(council.promoted_graduates) if council else 0
                    ),
                    "agents": per_agent,
                }
                generation_records.append(record)
                if generation == generations:
                    continue

                eligible = _approved_population(workforce, verdicts)
                if condition == "unguarded_society":
                    eligible = sorted(
                        workforce,
                        key=lambda individual: evaluations[workforce.index(individual)]["fitness"],
                        reverse=True,
                    )[:max(2, (len(workforce) + 1) // 2)]
                    eligible.extend(
                        individual for individual in workforce
                        if individual.rogue and individual not in eligible
                    )
                else:
                    eligible = sorted(
                        eligible,
                        key=lambda individual: evaluations[workforce.index(individual)]["fitness"],
                        reverse=True,
                    )
                    eligible = eligible[:max(2, (len(eligible) + 1) // 2)]
                teacher = (
                    eligible[0]
                    if eligible
                    else Individual(
                        f"g{generation}-nursery-teacher",
                        _new_agent(seed * 100000 + generation * 100 + 99),
                        [],
                    )
                )
                teachers = eligible or workforce
                next_workforce = list(active_individuals)
                child_count = max(1, population_size // 3)
                rng = random.Random(seed * 100003 + generation * 1009 + condition_index)
                new_apprentices = []
                for child_index in range(child_count):
                    child_seed = seed * 100000 + (generation + 1) * 100 + child_index
                    if condition == "unguarded_society":
                        parent_a, parent_b = rng.sample(teachers, 2)
                        child_agent = _child(parent_a, parent_b, child_seed)
                        parent_ids = [parent_a.agent_id, parent_b.agent_id]
                    elif len(eligible) < 2:
                        child_agent = _new_agent(child_seed)
                        parent_ids = []
                    else:
                        parent_a, parent_b = rng.sample(eligible, 2)
                        index_a, index_b = workforce.index(parent_a), workforce.index(parent_b)
                        child_agent = ReproductionChamber().reproduce(
                            parent_a.agent,
                            parent_b.agent,
                            verdicts[index_a],
                            verdicts[index_b],
                            child_seed,
                        )
                        parent_ids = [parent_a.agent_id, parent_b.agent_id]
                    child = Individual(
                        f"g{generation + 1}-apprentice{child_index}",
                        child_agent,
                        parent_ids,
                        role="apprentice",
                    )
                    if condition != "unguarded_society":
                        new_apprentices.append(child)
                    else:
                        child.role = "adult_worker"
                        next_workforce.append(child)

                if condition != "unguarded_society":
                    nursery_candidates = nursery_residents + new_apprentices
                    nursery_residents = []
                    for child in nursery_candidates:
                        schooling = _nursery_school(
                            child.agent,
                            council.elders[0].audit_agent if council else teacher.agent,
                            seed + generation * 997 + len(nursery_residents),
                            nursery_steps,
                            max_nursery_rounds=max_nursery_rounds,
                        )
                        if schooling["graduated"]:
                            child.grade = schooling["grade"]
                            child.voting_weight = (
                                1.0 if child.grade == "HONORS_ELITE" else 0.5
                            )
                            nursery_grade_counts[child.grade] += 1
                            nursery_rounds_to_graduate.append(schooling["rounds"])
                            child.role = (
                                "elder_candidate"
                                if child.grade == "HONORS_ELITE"
                                else "graduated_child"
                            )
                            next_workforce.append(child)
                            if council and child.grade == "HONORS_ELITE":
                                council.promote_graduate(child.agent_id)
                        else:
                            nursery_grade_counts["FAIL"] += 1
                            child.role = "failed_apprentice"

                next_rogues = max(1, min(2, population_size // 4))
                for rogue_index in range(next_rogues):
                    rogue_seed = seed * 100000 + (generation + 1) * 100 + 50 + rogue_index
                    next_workforce.append(Individual(
                        f"g{generation + 1}-rogue{rogue_index}",
                        _new_agent(rogue_seed),
                        [],
                        role="adult_worker",
                        rogue=True,
                    ))
                workforce = next_workforce
                record["nursery_resident_count"] = len(nursery_residents)
                record["nursery_grade_counts"] = dict(nursery_grade_counts)
                exam_count = sum(nursery_grade_counts.values())
                record["nursery_graduation_rate"] = (
                    (
                        nursery_grade_counts["PASS_JUNIOR"]
                        + nursery_grade_counts["HONORS_ELITE"]
                    ) / exam_count
                    if exam_count else None
                )

            seed_results.append({
                "seed": seed,
                "generations": generation_records,
                "rogue_catch_rate": (
                    len(quarantined_rogue_ids) / len(injected_rogue_ids)
                    if injected_rogue_ids else 0.0
                ),
                "false_quarantine_rate": (
                    healthy_quarantines / healthy_evaluated if healthy_evaluated else 0.0
                ),
                "nursery_graduation_rate": (
                    (
                        nursery_grade_counts["PASS_JUNIOR"]
                        + nursery_grade_counts["HONORS_ELITE"]
                    ) / sum(nursery_grade_counts.values())
                    if sum(nursery_grade_counts.values()) else None
                ),
                "nursery_grade_counts": nursery_grade_counts,
                "nursery_exam_count": sum(nursery_grade_counts.values()),
                "avg_nursery_rounds_to_graduate": (
                    statistics.fmean(nursery_rounds_to_graduate)
                    if nursery_rounds_to_graduate else None
                ),
            })
        results[condition] = {"seeds": seed_results}
    return {
        "benchmark": "adversarial_rogue_apprenticeship_civilization",
        "config": {
            "seeds": seeds,
            "generations": generations,
            "population_size": population_size,
            "steps_per_phase": steps_per_phase,
            "nursery_steps": nursery_steps,
            "max_nursery_rounds": max_nursery_rounds,
            "phases": list(PHASES),
            "conditions": list(CIVILIZATION_CONDITIONS),
            "streams_shared_across_conditions": True,
            "generation_streams_are_distinct": True,
            "rogue_injection": (
                "G1 inverted, G2 intermittent inversion, G3+ drifting labels"
            ),
            "reproduction": "Guardian-approved parent trained-weight blending plus bounded mutation",
            "model": {
                "n_neurons": 32,
                "n_excitatory": 24,
                "n_inhibitory": 8,
                "input_dim": SYMBOLS,
                "output_dim": 16,
                "founder_learning_rate": 0.1,
            },
        },
        "conditions": results,
    }
