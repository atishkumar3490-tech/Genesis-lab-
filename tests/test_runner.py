import json

from experiments.run_baseline import main


def test_runner_writes_reproducible_metrics_schema(tmp_path):
    output_path = main([
        "--seeds", "0,1",
        "--steps", "3",
        "--output-dir", str(tmp_path),
    ])
    result = json.loads(output_path.read_text(encoding="utf-8"))
    assert {"timestamp", "environment", "config", "network", "trials", "runtime_seconds"} <= result.keys()
    assert {"python", "numpy", "torch"} <= result["environment"].keys()
    assert result["config"]["seeds"] == [0, 1]
    assert result["config"]["steps"] == 3
    assert result["network"]["neurons"] == {
        "total": 128,
        "excitatory": 102,
        "inhibitory": 26,
    }
    assert result["network"]["synapses"] > 0
    assert len(result["trials"]) == 2
    for trial in result["trials"]:
        assert {"excitatory", "inhibitory"} == trial["firing_rates"].keys()
        assert trial["health"] == {"finite": True, "nan_count": 0, "inf_count": 0}
        assert trial["runtime_seconds"] >= 0
