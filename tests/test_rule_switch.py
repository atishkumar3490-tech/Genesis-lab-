import json
import math

from experiments.exp_rule_switch import main


def test_rule_switch_writes_finite_metrics_and_artifacts(tmp_path):
    results_path = main([
        "--seeds", "0",
        "--steps-per-phase", "2",
        "--output-dir", str(tmp_path),
    ])
    results = json.loads(results_path.read_text(encoding="utf-8"))
    assert set(results["conditions"]) == {
        "static_baseline",
        "plasticity_only",
        "genesis_full",
    }
    for condition in results["conditions"].values():
        assert len(condition["seeds"]) == 1
        aggregate = condition["aggregated"]
        assert aggregate["health"]["finite"]
        assert math.isfinite(aggregate["forgetting_delta"]["mean"])
        for phase in ("phase_a", "phase_b", "phase_a_recall"):
            assert math.isfinite(aggregate["phases"][phase]["accuracy"]["mean"])
            assert math.isfinite(aggregate["phases"][phase]["loss"]["mean"])
    assert (tmp_path / "summary.md").is_file()
    assert (tmp_path / "learning_curve.png").is_file()
    assert (tmp_path / "learning_curve.png").stat().st_size > 0
