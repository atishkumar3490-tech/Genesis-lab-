import json
import math

import torch

from experiments.exp_civilization_v2 import main
from genesis import GenesisAgent, NIEConfig
from genesis.guardian import (
    ElderCouncil,
    FilteredElderGuardian,
    Guardian,
    GuardianVerdict,
    VerificationBuffer,
)
from genesis.reproduction import ReproductionChamber
from genesis.society import (
    Individual,
    _approved_population,
    _ensemble_accuracy,
    _evaluate,
    _graduation_eligible,
    _new_agent,
    _nursery_school,
)


def _agent(seed=0):
    return GenesisAgent(
        config=NIEConfig(
            n_neurons=16,
            ei_ratio=0.75,
            input_dim=8,
            output_dim=6,
            connection_prob=0.5,
            seed=seed,
            homeostasis_enabled=False,
        ),
        seed=seed,
        memory_capacity=8,
        context_aware=False,
        surprise_gating=False,
        calibrate=False,
    )


def _trace(accuracy=0.8, firing_rate=0.04):
    return {
        "phases": {
            phase: {
                "loss": [0.7, 0.8],
                "accuracy": [accuracy, accuracy],
                "firing_rates": {
                    "excitatory": [firing_rate],
                    "inhibitory": [firing_rate],
                },
            }
            for phase in ("A1", "B1", "A2")
        }
    }


def test_reproduction_inherits_trained_weights_deterministically():
    parent_a, parent_b = _agent(1), _agent(2)
    with torch.no_grad():
        for parent, value in ((parent_a, 0.15), (parent_b, 0.75)):
            for system in (parent.system, parent.context_system):
                for parameter in system.parameters():
                    parameter.fill_(value)
    approved = GuardianVerdict(True, [], 1.0)
    chamber = ReproductionChamber(mutation_scale=0)
    child_a = chamber.reproduce(parent_a, parent_b, approved, approved, seed=31)
    child_b = chamber.reproduce(parent_a, parent_b, approved, approved, seed=31)
    parent_weights = parent_a.export_weights()
    child_weights = child_a.export_weights()
    assert any(
        not torch.equal(child_weights[name], parent_weights[name])
        for name in parent_weights
    )
    assert all(torch.equal(child_weights[name], child_b.export_weights()[name]) for name in child_weights)
    assert all(
        torch.all((child_weights[name] >= 0.15) & (child_weights[name] <= 0.75))
        for name in child_weights
    )


def test_nursery_schooling_changes_apprentice_weights_and_checks_readiness():
    child, teacher = _agent(3), _agent(4)
    with torch.no_grad():
        child.system.core.readout.bias.fill_(1.0)
    before = child.system.fast_weights.detach().clone()
    context_before = child.context_system.fast_weights.detach().clone()
    assert any(key.startswith("context.") for key in child.export_weights())
    readiness = _nursery_school(child, teacher, seed=19, steps=20)
    assert not torch.equal(before, child.system.fast_weights)
    assert not torch.equal(context_before, child.context_system.fast_weights)
    assert math.isfinite(readiness["accuracy"])
    assert readiness["finite"]
    assert isinstance(readiness["graduated"], bool)


def test_fast_high_performing_agent_is_not_quarantined():
    agent = _agent()
    agent.learning_rate = 8.0
    verdict = Guardian().audit(agent, _trace(accuracy=0.9, firing_rate=0.8))
    assert verdict.approved


def test_high_learning_speed_is_not_a_quarantine_reason():
    agent = _agent()
    agent.learning_rate = 12.0
    assert Guardian().audit(
        agent, _trace(accuracy=0.45, firing_rate=0.8)
    ).approved


def test_filtered_elder_uses_an_independent_adaptive_spiking_agent():
    elder = FilteredElderGuardian(seed=5)
    worker = _agent(6)
    with torch.no_grad():
        elder.audit_agent.system.core.readout.bias.fill_(1.0)
    before = elder.audit_agent.system.fast_weights.detach().clone()
    assert elder.audit(worker, _trace()).approved
    assert not torch.equal(before, elder.audit_agent.system.fast_weights)
    assert all(
        worker_parameter.data_ptr() != elder_parameter.data_ptr()
        for worker_parameter, elder_parameter in zip(
            worker.system.parameters(), elder.audit_agent.system.parameters()
        )
    )


def test_persistent_inverted_rogue_is_quarantined():
    agent = _agent()
    trace = _trace(accuracy=0.0)
    verdict = Guardian().audit(agent, trace)
    assert not verdict.approved
    assert "rogue_behavior" in verdict.violations


def test_guardian_detects_peer_consensus_disagreement_and_entropy_instability():
    agent = _agent()
    trace = _trace(accuracy=0.45)
    for phase in trace["phases"].values():
        phase["predictions"] = [0] * 20
        phase["targets"] = [0, 1] * 10
        phase["reference_predictions"] = [1] * 20
        phase["probabilities"] = [[0.99, 0.01], [0.01, 0.99]] * 10
    verdict = Guardian().audit(agent, trace)
    assert not verdict.approved
    assert "rogue_behavior" in verdict.violations


def test_injected_label_inverter_scores_its_actual_sabotaged_predictions():
    rogue = _new_agent(21)
    result = _evaluate(rogue, seed=22, steps_per_phase=60, rogue=True)
    assert result["fitness"] < 0.5
    assert not Guardian().audit(rogue, result["trace"]).approved


def test_verification_buffer_filters_single_spikes_and_rollback_restores_checkpoint():
    buffer = VerificationBuffer(capacity=4, confirmations=2)
    assert buffer.stage(["noisy_spike"]) == []
    assert buffer.stage([]) == []
    assert buffer.stage(["noisy_spike"]) == ["noisy_spike"]

    elder = FilteredElderGuardian()
    assert elder.update(["loss_spike"]) == []
    assert elder.update(["loss_spike"]) == ["loss_spike"]
    safe_state = dict(elder.audit_state)
    elder.update(["new_anomaly"], validation_accuracy=0.2)
    assert elder.audit_state == safe_state
    assert elder.rollback_count == 1


def test_elder_council_scales_with_workforce():
    council = ElderCouncil()
    council.scale(9)
    assert len(council.elders) == 3
    assert len({id(elder.audit_state) for elder in council.elders}) == 3
    assert len({id(elder.audit_agent) for elder in council.elders}) == 3


def test_rejected_workers_are_excluded_from_production_and_reproduction_pools():
    workers = [
        Individual("healthy", _agent(10), []),
        Individual("quarantined", _agent(11), []),
    ]
    approved = GuardianVerdict(True, [], 1.0)
    rejected = GuardianVerdict(False, ["rogue_behavior"], 0.0)
    eligible = _approved_population(workers, [approved, rejected])
    assert [worker.agent_id for worker in eligible] == ["healthy"]


def test_graduation_gate_rejects_chance_level_and_unstable_children():
    assert not _graduation_eligible(0.50, True)
    assert not _graduation_eligible(0.80, False)
    assert not _graduation_eligible(0.80, True, guardian_approved=False)
    assert not _graduation_eligible(float("nan"), True)
    assert _graduation_eligible(0.70, True)


def test_nursery_grades_junior_and_honors_apprentices():
    from genesis.society import _grade_apprentice

    assert _grade_apprentice(0.69, True, True) == "FAIL"
    assert _grade_apprentice(0.75, True, True) == "PASS_JUNIOR"
    assert _grade_apprentice(0.95, True, True) == "HONORS_ELITE"
    assert _grade_apprentice(0.95, True, False) == "FAIL"


def test_weighted_workforce_vote_uses_grade_weights_and_label_independent_ties():
    evaluations = [
        {"sample_predictions": [(1, 1)], "voting_weight": 1.0},
        {"sample_predictions": [(0, 1)], "voting_weight": 0.5},
    ]
    assert _ensemble_accuracy(evaluations) == 1.0
    evaluations[0]["voting_weight"] = 0.5
    evaluations[1]["voting_weight"] = 1.0
    assert _ensemble_accuracy(evaluations) == 0.0


def test_promoting_a_graduate_preserves_verification_history():
    council = ElderCouncil(seed=17)
    elder = council.elders[0]
    elder.update(["persistent_anomaly"])
    council.promote_graduate("graduate-1")
    assert council.elders[0] is elder
    assert elder.buffer.stage(["persistent_anomaly"]) == ["persistent_anomaly"]


def test_civilization_v2_smoke_writes_measured_artifacts(tmp_path):
    results_path = main([
        "--seeds", "0",
        "--generations", "2",
        "--population-size", "2",
        "--steps-per-phase", "2",
        "--nursery-steps", "2",
        "--output-dir", str(tmp_path),
    ])
    results = json.loads(results_path.read_text(encoding="utf-8"))
    assert results["config"]["conditions"] == [
        "unguarded_society",
        "frozen_guardian_nursery",
        "filtered_elder_civilization",
    ]
    for condition in results["conditions"].values():
        assert len(condition["seeds"][0]["generations"]) == 2
        assert set(condition["seeds"][0]["nursery_grade_counts"]) == {
            "FAIL", "PASS_JUNIOR", "HONORS_ELITE",
        }
    assert (tmp_path / "summary.md").is_file()
    assert "PASS_JUNIOR" in (tmp_path / "summary.md").read_text(encoding="utf-8")
    assert (tmp_path / "civilization_v2.png").stat().st_size > 0
