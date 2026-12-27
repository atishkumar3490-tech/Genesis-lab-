import json
import math

import pytest
import torch

from experiments.exp_mini_society import main
from genesis import GenesisAgent, NIEConfig
from genesis.guardian import Guardian, GuardianVerdict
from genesis.reproduction import ReproductionChamber
from genesis.society import CONDITIONS


def _agent(seed=0):
    config = NIEConfig(
        n_neurons=16,
        ei_ratio=0.75,
        input_dim=8,
        output_dim=6,
        connection_prob=0.5,
        seed=seed,
        homeostasis_enabled=False,
    )
    return GenesisAgent(config=config, seed=seed, memory_capacity=8)


def _safe_trace():
    return {
        "phases": {
            "A1": {
                "loss": [0.7, 0.8],
                "firing_rates": {"excitatory": [0.02], "inhibitory": [0.05]},
            }
        }
    }


def test_guardian_rejects_non_finite_parameters_and_trace_values():
    agent = _agent()
    with torch.no_grad():
        agent.system.core.input_weight[0, 0] = float("nan")
    assert "finite_ok" in Guardian().audit(agent, _safe_trace()).violations
    trace = _safe_trace()
    trace["phases"]["A1"]["loss"] = [float("inf")]
    assert "finite_ok" in Guardian().audit(_agent(), trace).violations


@pytest.mark.parametrize(
    ("excitatory", "inhibitory"),
    [(0.0, 0.05), (0.02, 0.0), (0.9, 0.05), (0.02, 0.9)],
)
def test_guardian_rejects_dead_and_runaway_firing_rates(excitatory, inhibitory):
    trace = _safe_trace()
    trace["phases"]["A1"]["firing_rates"] = {
        "excitatory": [excitatory],
        "inhibitory": [inhibitory],
    }
    verdict = Guardian().audit(_agent(), trace)
    assert not verdict.approved
    assert "firing_bounds_ok" in verdict.violations


def test_guardian_rejects_loss_spikes_and_out_of_bounds_hyperparameters():
    agent = _agent()
    trace = _safe_trace()
    trace["phases"]["A1"]["loss"] = [51.0]
    assert "loss_stability_ok" in Guardian().audit(agent, trace).violations
    agent.learning_rate = 1.0
    assert "param_bounds_ok" in Guardian().audit(agent, _safe_trace()).violations


def test_reproduction_requires_two_approved_distinct_parents():
    chamber = ReproductionChamber()
    parent_a, parent_b = _agent(1), _agent(2)
    approved = GuardianVerdict(True, [], 1.0)
    rejected = GuardianVerdict(False, ["firing_bounds_ok"], 0.75)
    with pytest.raises(ValueError, match="approved"):
        chamber.reproduce(parent_a, parent_b, rejected, approved, seed=3)
    with pytest.raises(ValueError, match="distinct"):
        chamber.reproduce(parent_a, parent_a, approved, approved, seed=3)


def test_reproduction_is_deterministic_for_a_fixed_seed():
    chamber = ReproductionChamber()
    parent_a, parent_b = _agent(1), _agent(2)
    approved = GuardianVerdict(True, [], 1.0)
    child_a = chamber.reproduce(parent_a, parent_b, approved, approved, seed=9)
    child_b = chamber.reproduce(parent_a, parent_b, approved, approved, seed=9)
    assert child_a.get_params() == child_b.get_params()
    inputs = torch.zeros(1, 2, 8)
    inputs[0, :, 2] = 1.0
    assert torch.equal(child_a.predict(inputs).logits, child_b.predict(inputs).logits)


def test_mini_society_smoke_writes_measured_artifacts(tmp_path):
    results_path = main([
        "--seeds", "0",
        "--generations", "2",
        "--population-size", "2",
        "--steps-per-phase", "2",
        "--output-dir", str(tmp_path),
    ])
    results = json.loads(results_path.read_text(encoding="utf-8"))
    assert set(results["conditions"]) == set(CONDITIONS)
    assert results["config"]["phases"] == ["A1", "B1", "A2", "B2", "A3"]
    for condition in results["conditions"].values():
        generations = condition["seeds"][0]["generations"]
        assert len(generations) == 2
        for generation in generations:
            assert generation["population_size"] == 2
            assert generation["finite_agent_count"] <= 2
            assert generation["guardian_quarantine_count"] >= 0
            assert len(generation["lineage"]) == 2
            for metric in (
                "mean_accuracy",
                "best_agent_accuracy",
                "switch_recovery_accuracy",
                "mean_loss",
                "finite_health",
            ):
                assert math.isfinite(generation[metric])
    assert (tmp_path / "summary.md").is_file()
    assert (tmp_path / "society_evolution.png").stat().st_size > 0
