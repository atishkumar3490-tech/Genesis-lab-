#!/usr/bin/env python3
"""Run reproducible CPU baseline trials and save their metrics as JSON."""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy
import torch

from genesis import NIEConfig, NIECore


def parse_seeds(value: str) -> list[int]:
    try:
        seeds = [int(item.strip()) for item in value.split(",") if item.strip()]
    except ValueError as error:
        raise argparse.ArgumentTypeError("seeds must be comma-separated integers") from error
    if not seeds:
        raise argparse.ArgumentTypeError("provide at least one seed")
    return seeds


def run_baseline(seeds: list[int], steps: int) -> dict:
    if steps < 1:
        raise ValueError("steps must be >= 1")
    config = NIEConfig()
    trials = []
    for seed in seeds:
        started = time.perf_counter()
        core = NIECore(NIEConfig(seed=seed))
        core.eval()
        generator = torch.Generator(device="cpu").manual_seed(seed)
        inputs = torch.randn(1, steps, config.input_dim, generator=generator)
        with torch.no_grad():
            output = core(inputs)
        elapsed = time.perf_counter() - started
        values = torch.cat((
            output.spikes.reshape(-1),
            output.readout.reshape(-1),
            *(tensor.reshape(-1) for tensor in output.state.__dict__.values()),
        ))
        nan_count = int(torch.isnan(values).sum().item())
        inf_count = int(torch.isinf(values).sum().item())
        rates = output.rates[0]
        trials.append({
            "seed": seed,
            "firing_rates": {
                "excitatory": rates[:core.n_exc].mean().item(),
                "inhibitory": rates[core.n_exc:].mean().item(),
            },
            "health": {
                "finite": nan_count == 0 and inf_count == 0,
                "nan_count": nan_count,
                "inf_count": inf_count,
            },
            "runtime_seconds": elapsed,
        })
    core_config = NIEConfig()
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "python": platform.python_version(),
            "numpy": numpy.__version__,
            "torch": torch.__version__,
        },
        "config": {
            "seeds": seeds,
            "steps": steps,
            "core": core_config.__dict__,
        },
        "network": {
            "neurons": {
                "total": core_config.n_neurons,
                "excitatory": core_config.n_exc,
                "inhibitory": core_config.n_inh,
            },
            "synapses": core.synapse_count,
        },
        "trials": trials,
        "runtime_seconds": sum(trial["runtime_seconds"] for trial in trials),
    }


def main(argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=parse_seeds, default=parse_seeds("0,1,2"))
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/baseline"))
    args = parser.parse_args(argv)
    if args.steps < 1:
        parser.error("--steps must be >= 1")
    result = run_baseline(args.seeds, args.steps)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.output_dir / "baseline.json"
    output_path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(output_path)
    return output_path


if __name__ == "__main__":
    main()
