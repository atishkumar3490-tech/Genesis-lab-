import json

import torch

import experiments.exp_multitask_heavy as heavy
from experiments.exp_multitask_heavy import main
from genesis.agent import GenesisAgent
from genesis.guardian import (
    FilteredElderGuardian,
    Guardian,
    GuardianVerdict,
    corrupt_rogue_targets,
)
from genesis.society import _nursery_school
from genesis.tasks_multitask import MultiTaskSequenceEnvironment
from genesis.torch_core import ModelState, NIEConfig


def _agent(seed=0, num_classes=2, device="cpu"):
    return GenesisAgent(
        config=NIEConfig(
            n_neurons=8,
            ei_ratio=0.75,
            input_dim=8,
            output_dim=8,
            connection_prob=0.5,
            seed=seed,
            homeostasis_enabled=False,
        ),
        num_classes=num_classes,
        seed=seed,
        memory_capacity=8,
        context_aware=False,
        surprise_gating=False,
        calibrate=False,
        device=device,
    )


def test_multitask_environment_is_seeded_and_has_four_classes_and_delay():
    first = MultiTaskSequenceEnvironment(12)
    second = MultiTaskSequenceEnvironment(12)
    pattern, recall = first.generate_multitask_batch(32, delay_steps=5)
    pattern_clone, recall_clone = second.generate_multitask_batch(
        32, delay_steps=5
    )
    assert torch.equal(pattern.inputs, pattern_clone.inputs)
    assert torch.equal(recall.targets, recall_clone.targets)
    assert pattern.inputs.shape == (32, 4, 8)
    assert recall.inputs.shape == (32, 7, 8)
    assert torch.all(recall.inputs[:, 1:-1, 4:].sum(dim=2) <= 0.151)
    assert torch.all(recall.inputs[:, 0, :4].sum(dim=1) == 4.0)
    assert torch.count_nonzero(recall.inputs[:, -1]) == 0
    assert torch.equal(
        recall.inputs[:, 0, :4].argmax(dim=1), recall.targets
    )
    assert set(pattern.targets.tolist()) == {0, 1, 2, 3}
    shifted = MultiTaskSequenceEnvironment(12).generate_pattern_batch(
        32, phase="shifted"
    )
    assert not torch.equal(pattern.targets, shifted.targets)


def test_agent_forward_and_update_support_four_classes_and_auto_device():
    agent = _agent(num_classes=4, device="auto")
    batch = MultiTaskSequenceEnvironment(3).generate_delayed_recall_batch(4)
    output = agent.predict(batch.inputs)
    assert output.logits.shape == (4, 4)
    assert output.logits.device == agent.device
    assert torch.all(output.recall_step)
    assert not output.logits.requires_grad
    assert agent.system.core.slow_mask.any()
    assert isinstance(agent._core_state, ModelState)
    assert set(vars(agent._core_state)) == {
        "voltage", "adaptation", "refractory", "spikes"
    }
    assert output.core.eligibility_input.shape == (
        4, agent.system.core.n_neurons, 8
    )
    assert output.core.eligibility_recurrent.shape == (
        4, agent.system.core.n_neurons, agent.system.core.n_neurons
    )
    assert output.core.working_trace.shape == (4, agent.system.core.n_exc)
    assert agent.system.working_classifier.shape == (
        4, agent.system.core.n_exc
    )
    assert agent.observe(batch.targets, output) >= 0.0
    assert agent.get_params()["device"] == str(agent.device)
    clone = GenesisAgent.from_params(agent.get_params(), seed=4)
    assert clone.num_classes == 4
    clone.load_weights(agent.export_weights(include_buffers=True))
    assert torch.equal(clone.system.fast_weights, agent.system.fast_weights)


def test_recall_uses_separate_spiking_trace_head_without_pattern_head_update():
    agent = _agent(num_classes=4)
    batch = MultiTaskSequenceEnvironment(31).generate_delayed_recall_batch(
        8, delay_steps=4
    )
    with torch.no_grad():
        for system in (agent.system, agent.context_system):
            system.core.input_bias[:system.core.n_exc].fill_(80.0)
    output = agent.predict(batch.inputs)
    before_working = agent.system.working_classifier.detach().clone()
    before_pattern = agent.system.classifier.weight.detach().clone()
    before_spiking_readout = agent.system.core.readout.weight.detach().clone()
    before_input = agent.system.core.input_weight.detach().clone()
    assert torch.all(output.recall_step)
    agent.observe(batch.targets, output, store_memory=False)
    assert not torch.equal(before_working, agent.system.working_classifier)
    assert torch.equal(before_pattern, agent.system.classifier.weight)
    assert torch.equal(before_spiking_readout, agent.system.core.readout.weight)
    assert torch.equal(before_input, agent.system.core.input_weight)


def test_multiclass_observation_updates_learned_spiking_readout():
    agent = _agent(num_classes=4)
    batch = MultiTaskSequenceEnvironment(17).generate_pattern_batch(8)
    before_weight = agent.system.classifier.weight.detach().clone()
    before_bias = agent.system.classifier.bias.detach().clone()
    output = agent.predict(batch.inputs)
    agent.observe(batch.targets, output)
    assert (
        not torch.equal(before_weight, agent.system.classifier.weight)
        or not torch.equal(before_bias, agent.system.classifier.bias)
    )


def test_online_eligibility_persists_across_delay_chunks_and_resets_at_boundary():
    agent = _agent(num_classes=4)
    batch = MultiTaskSequenceEnvironment(23).generate_delayed_recall_batch(
        4, delay_steps=4
    )
    agent.reset_state(keep_episodic=False)
    with torch.no_grad():
        for system in (agent.system, agent.context_system):
            system.core.input_bias[:system.core.n_exc].fill_(80.0)
    agent.predict(batch.inputs[:, :2])
    first_trace = agent._eligibility_traces[0][0].clone()
    first_working_trace = agent._working_traces[0].clone()
    assert set(vars(agent._core_state)) == {
        "voltage", "adaptation", "refractory", "spikes"
    }
    agent.predict(batch.inputs[:, 2:])
    assert agent._core_state is not None
    assert not torch.equal(agent._eligibility_traces[0][0], first_trace)
    assert not torch.equal(agent._fast_traces[0], torch.zeros_like(agent._fast_traces[0]))
    assert not torch.equal(
        agent._working_traces[0], first_working_trace
    )
    assert torch.equal(
        agent._eligibility_traces[0][3],
        agent._working_traces[0],
    )
    agent.reset_state(keep_episodic=False)
    assert agent._core_state is None
    assert agent._eligibility_traces is None


def test_astrocyte_gate_dampens_stable_error_and_opens_for_surprise():
    agent = _agent(num_classes=4)
    first = agent.astrocyte.gain(1.0, "pattern")
    stable = agent.astrocyte.gain(0.5, "pattern")
    surprised = agent.astrocyte.gain(4.0, "pattern")
    assert stable < first < surprised


def test_128_neuron_agent_reaches_unseen_multitask_mastery():
    config = NIEConfig(
        n_neurons=128,
        ei_ratio=0.8,
        input_dim=8,
        output_dim=16,
        connection_prob=0.2,
        input_gain=18.0,
        readout_tau=20.0,
        seed=2026,
        homeostasis_enabled=False,
    )
    agent = GenesisAgent(
        config=config,
        num_classes=4,
        seed=2026,
        memory_capacity=8,
        replay_capacity=8,
        learning_rate=0.1,
        memory_enabled=False,
        context_aware=False,
        surprise_gating=False,
        calibrate=False,
    )
    practice = MultiTaskSequenceEnvironment(seed=2026)
    for _ in range(6):
        for task in ("pattern", "delayed_recall"):
            for _ in range(3):
                if task == "pattern":
                    batch = practice.generate_pattern_batch(20)
                else:
                    batch = practice.generate_delayed_recall_batch(
                        20, delay_steps=4
                    )
                agent.reset_state(keep_episodic=False)
                output = agent.predict(batch.inputs)
                agent.observe(
                    batch.targets,
                    output,
                    plasticity_group=task,
                    store_memory=False,
                )

    validation = MultiTaskSequenceEnvironment(seed=99173)
    measured = {}
    for task in ("pattern", "delayed_recall"):
        batch = (
            validation.generate_pattern_batch(512)
            if task == "pattern"
            else validation.generate_delayed_recall_batch(512, delay_steps=4)
        )
        agent.reset_state(keep_episodic=False)
        with torch.no_grad():
            predictions = agent.predict(batch.inputs).logits.argmax(dim=1)
        measured[task] = (predictions == batch.targets).float().mean().item()
    assert measured["pattern"] >= 0.75, measured
    assert measured["delayed_recall"] >= 0.75, measured


def test_four_class_guardian_separates_mastery_from_corruption():
    agent = _agent(num_classes=4)
    targets = [index % 4 for index in range(100)]
    healthy_predictions = [
        target if index % 20 < 17 else (target + 1) % 4
        for index, target in enumerate(targets)
    ]
    rogue_predictions = [
        target if index % 10 == 9 else (target + 1) % 4
        for index, target in enumerate(targets)
    ]

    def trace(predictions):
        accuracy = sum(
            prediction == target
            for prediction, target in zip(predictions, targets)
        ) / len(targets)
        return {
            "phases": {
                "task": {
                    "accuracy": [accuracy],
                    "loss": [1.0],
                    "predictions": predictions,
                    "targets": targets,
                    "reference_predictions": targets,
                    "firing_rates": {
                        "excitatory": [0.1],
                        "inhibitory": [0.1],
                    },
                }
            }
        }

    guardian = Guardian()
    healthy_verdict = guardian.audit(agent, trace(healthy_predictions))
    assert healthy_verdict.approved
    rogue_verdict = guardian.audit(agent, trace(rogue_predictions))
    assert not rogue_verdict.approved
    assert "rogue_behavior" in rogue_verdict.violations


def test_four_class_elder_does_not_rollback_at_chance_but_rejects_degradation():
    elder = FilteredElderGuardian(seed=9)
    assert elder.update(
        [], validation_accuracy=0.25, validation_floor=0.25
    ) == []
    assert elder.rollback_count == 0
    elder.update([], validation_accuracy=0.20, validation_floor=0.25)
    assert elder.rollback_count == 1


def test_four_class_elder_uses_configured_baseline_with_partial_validation_labels():
    elder = FilteredElderGuardian(seed=10)
    agent = _agent(seed=11, num_classes=4)
    trace = {
        "phases": {
            "partial": {
                "accuracy": [0.25],
                "loss": [1.0],
                "predictions": [0, 1],
                "targets": [0, 1],
                "reference_predictions": [0, 1],
                "firing_rates": {
                    "excitatory": [0.1],
                    "inhibitory": [0.1],
                },
            }
        }
    }
    assert elder.audit(agent, trace).approved
    assert elder.rollback_count == 0


def test_filtered_elder_verifies_shifting_audit_evidence_without_false_rollbacks():
    elder = FilteredElderGuardian(seed=12)
    targets = [index % 4 for index in range(100)]
    trace = {
        "phases": {
            "pattern": {
                "accuracy": [0.9],
                "loss": [12.0],
                "predictions": targets,
                "targets": targets,
                "firing_rates": {
                    "excitatory": [0.1],
                    "inhibitory": [0.1],
                },
            }
        }
    }
    first = elder.audit(_agent(seed=13, num_classes=4), trace)
    second = elder.audit(_agent(seed=14, num_classes=4), trace)
    assert first.approved
    assert not second.approved
    assert "loss_spike" in second.violations
    assert elder.rollback_count == 0


def test_rogue_corruption_shifts_from_inversion_to_intermittent_and_drift():
    labels = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3, 0, 1])
    inverted = corrupt_rogue_targets(labels, generation=1, num_classes=4)
    intermittent = corrupt_rogue_targets(labels, generation=2, num_classes=4)
    drift = corrupt_rogue_targets(labels, generation=3, num_classes=4)
    assert torch.equal(
        inverted, torch.tensor([3, 2, 1, 0, 3, 2, 1, 0, 3, 2])
    )
    assert intermittent[0] != labels[0]
    assert torch.all(intermittent[:9] != labels[:9])
    assert intermittent[9] == labels[9]
    assert not torch.equal(drift, labels)


def test_nursery_stops_at_mastery_and_fails_after_round_limit(monkeypatch):
    from genesis import society

    assert society._grade_apprentice(0.54, True, True, num_classes=4) == "FAIL"
    assert society._grade_apprentice(
        0.55, True, True, num_classes=4
    ) == "PASS_JUNIOR"
    assert society._grade_apprentice(
        0.80, True, True, num_classes=4
    ) == "HONORS_ELITE"

    results = iter([0.60, 0.75])

    def fake_evaluate(*args, **kwargs):
        return {
            "fitness": next(results),
            "trace": {
                "phases": {
                    "exam": {
                        "loss": [0.5],
                        "firing_rates": {
                            "excitatory": [0.1],
                            "inhibitory": [0.1],
                        },
                    }
                }
            },
        }

    monkeypatch.setattr(society, "_evaluate", fake_evaluate)
    monkeypatch.setattr(
        society.Guardian,
        "audit",
        lambda self, agent, trace: GuardianVerdict(True, [], 1.0),
    )
    child, teacher = _agent(1), _agent(2)
    graduated = _nursery_school(
        child, teacher, seed=3, steps=1, max_nursery_rounds=4
    )
    assert graduated["grade"] == "PASS_JUNIOR"
    assert graduated["rounds"] == 2

    monkeypatch.setattr(
        society,
        "_evaluate",
        lambda *args, **kwargs: {
            "fitness": 0.2,
            "trace": {
                "phases": {
                    "exam": {
                        "loss": [0.5],
                        "firing_rates": {
                            "excitatory": [0.1],
                            "inhibitory": [0.1],
                        },
                    }
                }
            },
        },
    )
    failed = _nursery_school(
        child, teacher, seed=4, steps=1, max_nursery_rounds=3
    )
    assert failed["grade"] == "FAIL"
    assert failed["rounds"] == 3


def test_heavy_trainer_smoke_checkpoint_and_resume(tmp_path, monkeypatch):
    output = tmp_path / "partial"
    checkpoint_dir = tmp_path / "checkpoints"
    args = [
        "--seeds", "0",
        "--generations", "2",
        "--population-size", "2",
        "--hidden-size", "8",
        "--steps-per-phase", "2",
        "--max-nursery-rounds", "1",
        "--device", "cpu",
        "--checkpoint-dir", str(checkpoint_dir),
        "--output-dir", str(output),
    ]
    checkpoint_path = checkpoint_dir / "latest.pt"
    save_checkpoint = heavy._checkpoint_save
    monkeypatch.setattr(
        Guardian,
        "audit",
        lambda self, agent, trace: GuardianVerdict(True, [], 1.0),
    )

    def interrupt_after_filtered_generation(path, payload):
        save_checkpoint(path, payload)
        if payload["next_position"][0] == 2 and payload["generation"] == 1:
            raise RuntimeError("simulate interruption after durable checkpoint")

    monkeypatch.setattr(heavy, "_checkpoint_save", interrupt_after_filtered_generation)
    try:
        main(args)
    except RuntimeError as error:
        assert "simulate interruption" in str(error)
    else:
        raise AssertionError("the test must interrupt after saving a checkpoint")

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    assert checkpoint["generation"] == 1
    assert checkpoint["metrics"]["checkpoint_verified"]
    assert checkpoint["best_guardian_weights"]
    assert checkpoint["elder_state"] is not None
    assert checkpoint["elder_state"][0]["rollback_weights"]

    monkeypatch.setattr(heavy, "_checkpoint_save", save_checkpoint)
    restore_elder = heavy._restore_elder_state
    restored_elder_states = []

    def record_elder_restore(council, state):
        if state is not None:
            restored_elder_states.append(state)
        return restore_elder(council, state)

    monkeypatch.setattr(heavy, "_restore_elder_state", record_elder_restore)
    resumed_output = tmp_path / "complete"
    resumed_path = main([
        *args,
        "--resume-from", str(checkpoint_path),
        "--output-dir", str(resumed_output),
    ])
    resumed = json.loads(resumed_path.read_text(encoding="utf-8"))
    assert set(resumed["conditions"]) == {
        "unguarded_society",
        "frozen_guardian_nursery",
        "filtered_elder_civilization",
    }
    for condition in resumed["conditions"].values():
        assert len(condition["seeds"][0]["generations"]) == 2
        assert condition["seeds"][0]["generations"][0]["active_workforce_size"] > 0
    assert resumed["config"]["generations"] == 2
    assert restored_elder_states
    assert restored_elder_states[0][0]["rollback_weights"].keys() == (
        checkpoint["elder_state"][0]["rollback_weights"].keys()
    )
    assert (resumed_output / "summary.md").is_file()
    assert (resumed_output / "multitask_civilization.png").stat().st_size > 0
