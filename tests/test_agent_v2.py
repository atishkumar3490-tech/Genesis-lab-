import json
import math

import torch

from experiments.exp_rule_switch_v2 import CONDITIONS, PHASES, main
from genesis import GenesisAgent, NIEConfig
from genesis.memory import EpisodicMemory, SurpriseDetector


def test_surprise_spike_temporarily_dampens_memory_and_boosts_plasticity():
    detector = SurpriseDetector(duration=3)
    assert not detector.observe(torch.tensor(1.0))
    assert detector.observe(torch.tensor(4.0))
    assert detector.active
    assert detector.memory_weight < 1.0
    assert detector.plasticity_scale > 1.0
    detector.observe(1.0)
    detector.observe(1.0)
    detector.observe(1.0)
    assert not detector.active
    assert detector.memory_weight == 1.0
    assert detector.plasticity_scale == 1.0


def test_episodic_retrieval_filters_by_context_signature():
    memory = EpisodicMemory(key_dim=2, value_dim=2, capacity=3)
    store = memory.init_store(1)
    store = memory.write(
        store,
        torch.tensor([[1.0, 0.0]]),
        torch.tensor([[1.0, 0.0]]),
        meta=torch.tensor([4]),
    )
    mismatched = memory.read(store, torch.tensor([[1.0, 0.0]]), meta=torch.tensor([5]))
    matched = memory.read(store, torch.tensor([[1.0, 0.0]]), meta=torch.tensor([4]))
    assert not mismatched.valid.item()
    assert torch.count_nonzero(mismatched.retrieved).item() == 0
    assert matched.valid.item()
    assert torch.equal(matched.retrieved, torch.tensor([[1.0, 0.0]]))


def test_agent_params_clone_initial_outputs_deterministically():
    config = NIEConfig(
        n_neurons=16,
        ei_ratio=0.75,
        input_dim=8,
        output_dim=6,
        connection_prob=0.5,
        seed=3,
        homeostasis_enabled=False,
    )
    original = GenesisAgent(config=config, seed=3, memory_capacity=8)
    clone = GenesisAgent.from_params(original.get_params(), seed=3)
    inputs = torch.zeros(1, 2, 8)
    inputs[0, :, 2] = 1.0
    original_output = original.predict(inputs)
    clone_output = clone.predict(inputs)
    assert torch.equal(original_output.logits, clone_output.logits)
    assert torch.isfinite(original_output.logits).all()
    assert original.get_params() == clone.get_params()


def test_agent_reset_clears_temporal_state_and_preserves_episodes_by_default():
    agent = GenesisAgent(memory_capacity=8)
    inputs = torch.zeros(1, 2, 8)
    inputs[0, :, 1] = 1.0
    output = agent.predict(inputs)
    agent.observe(torch.tensor([1]), output)
    assert agent.system.memory_state.episodic.valid.any()
    agent.reset_state()
    assert agent._core_state is None
    assert agent.system.memory_state.episodic.valid.any()


def test_five_phase_benchmark_smoke_writes_measured_artifacts(tmp_path):
    results_path = main([
        "--seeds", "0",
        "--steps-per-phase", "2",
        "--output-dir", str(tmp_path),
    ])
    results = json.loads(results_path.read_text(encoding="utf-8"))
    assert set(results["conditions"]) == set(CONDITIONS)
    assert results["config"]["phases"] == list(PHASES)
    for condition in results["conditions"].values():
        trial = condition["seeds"][0]
        assert set(trial["phases"]) == set(PHASES)
        assert set(trial["switch_recovery_accuracy"]) == set(PHASES[1:])
        aggregate = condition["aggregated"]
        assert aggregate["health"]["finite"]
        assert math.isfinite(aggregate["forgetting_delta"]["mean"])
        for phase in PHASES:
            assert math.isfinite(aggregate["phases"][phase]["accuracy"]["mean"])
            assert math.isfinite(aggregate["phases"][phase]["loss"]["mean"])
    assert (tmp_path / "summary.md").is_file()
    plot = tmp_path / "learning_curve_v2.png"
    assert plot.is_file()
    assert plot.stat().st_size > 0
