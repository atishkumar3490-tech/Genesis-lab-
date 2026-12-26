# Phase 0 Historical Artifact Audit & Reconciliation

**Scope:** Read-only audit of files and branch references visible in this checkout. No existing source files were modified. Observations below describe either repository contents, archived notebook output, or commands run in this checkout; interpretations and proposals are labeled separately.

## Deliverable A — Historical research report

### Inventory and limits

- The only visible local/remote branch reference is `copilot/audit-reconciliation-report` at `095dd42`. Other branches and their files are **MISSING / UNVERIFIED** in this checkout; this is not a claim that no other remote branches exist.
- The checkout contains 36 extracted experiment scripts, `/home/runner/work/Genesis-lab-/Genesis-lab-/archive/legacy_experiments/cell_00_synapse_exp001_lif_neuron.py` through `/home/runner/work/Genesis-lab-/Genesis-lab-/archive/legacy_experiments/cell_35_nie_batch2_v2_29tests.py`, the extraction utility `/home/runner/work/Genesis-lab-/Genesis-lab-/archive/extract_untitled2.py`, and stored output `/home/runner/work/Genesis-lab-/Genesis-lab-/archive/legacy_outputs/untitled2_outputs.txt`. The repository also contains `/home/runner/work/Genesis-lab-/Genesis-lab-/README.md`, `/home/runner/work/Genesis-lab-/Genesis-lab-/AGENTS.md`, and the earlier report `/home/runner/work/Genesis-lab-/Genesis-lab-/docs/PHASE0_RECONCILIATION.md`.
- No raw `Untitled2.ipynb`, standalone `src/`, `tests/`, or `experiments/` directory, nor `pyproject.toml`, `pytest.ini`, `tox.ini`, `setup.cfg`, or requirements/environment file, is present in the checkout. The notebook's contents and provenance therefore cannot be independently re-opened or re-verified here; stored extracted scripts and text output are the available evidence.
- The extraction utility maps notebook cells 00–35 to those 36 scripts. Its configured source path, `/content/drive/MyDrive/Colab Notebooks/Untitled2.ipynb`, is not available in this checkout.

### NIE Neural Core v1 — artifact present; runtime result historical

**Observed:** `/home/runner/work/Genesis-lab-/Genesis-lab-/archive/legacy_experiments/cell_33_nie_core_v1_pytorch.py` defines a PyTorch core configured for 128 neurons, `ei_ratio=0.8` (102 excitatory / 26 inhibitory), ALIF dynamics, and Dale-constrained recurrent weights. The source includes a seed setting (default `0`) and an embedded test harness.

**Archived output, not a fresh run:** `/home/runner/work/Genesis-lab-/Genesis-lab-/archive/legacy_outputs/untitled2_outputs.txt:4044-4074` records `torch 2.14.1+cpu | CUDA available: False`, the shape/population check `N=128 (E=102, I=26)`, and this exact summary:

```text
SUMMARY: 21 passed, 0 failed, 1 not run, of 22
```

The skipped check is `H4 CUDA device` (`CUDA not available`). The stored output also includes a `UserWarning` about converting a tensor requiring gradients to a scalar, and explicitly limits the learning smoke-test interpretation to optimizer/gradient-path plumbing, not generalization or intelligence.

### NIE Batch 2 — versions present; 37-test claim unverified

**Observed:** The archived builds are `/home/runner/work/Genesis-lab-/Genesis-lab-/archive/legacy_experiments/cell_34_nie_batch2_v1_22tests.py` and `/home/runner/work/Genesis-lab-/Genesis-lab-/archive/legacy_experiments/cell_35_nie_batch2_v2_29tests.py`. Both include core, fast-plasticity, working-memory, episodic-memory, and consolidation code/checks. The logged quick experiments specify `profile=quick, seeds=[0], iters=40`.

**Archived output, not a fresh run:**

- The v1 output at `/home/runner/work/Genesis-lab-/Genesis-lab-/archive/legacy_outputs/untitled2_outputs.txt:4080-4118` records seven task/data self-checks and:

  ```text
  SUMMARY: 20 passed, 2 partial (some sub-check NOT RUN), 0 failed of 22
  ```

  The partial results include CPU success with CUDA unavailable, and a Core v1 regression rerun whose CUDA check was not run.
- The v2 output at `/home/runner/work/Genesis-lab-/Genesis-lab-/archive/legacy_outputs/untitled2_outputs.txt:4190-4218` records:

  ```text
  [FAIL   ] 16 consolidation interface                      0.5s  NameError: name 'system' is not defined (line 2294)
  SUMMARY: 26 passed, 2 partial (some sub-check NOT RUN), 1 failed of 29
  ```

  Its two partial checks include CUDA-unavailable checks. The logged test failure is specifically `16 consolidation interface`.
- A **37-test** suite and a summary supporting the reported “37 tests” are **MISSING / UNVERIFIED**. The archived v2 output reports 29 Batch 2 tests plus seven task/data self-checks (36 checks); this does not establish a 37-test suite. The stored outputs also include warnings about converting gradient-tracked tensors to scalars.

### Experiment 006R — not found

**Observed:** No `Experiment 006R` artifact or source is present in the checkout. The only literal 006R occurrence found is the requested verification note in `/home/runner/work/Genesis-lab-/Genesis-lab-/AGENTS.md`; it is not an experiment artifact.

**Related but distinct artifact:** `/home/runner/work/Genesis-lab-/Genesis-lab-/archive/legacy_experiments/cell_32_nie_exp006_integrated_learning_memory.py` is Experiment 006, not 006R. The earlier report describes it as an 80-neuron NumPy experiment (64 E / 16 I); the available source/output include learning, eligibility, growth/pruning-related implementation, but do not establish those as an 006R result. Its stored run at `/home/runner/work/Genesis-lab-/Genesis-lab-/archive/legacy_outputs/untitled2_outputs.txt:4003-4038` ends in this traceback:

```text
ValueError: matmul: Input operand 1 has a mismatch in its core dimension 0, with gufunc signature (n?,k),(k,m?)->(n?,m?) (size 240 is different from 80)
```

The traceback points to `core.readout_W @ features + core.readout_bias`. Any 006R neuron count, 64/16 split, STDP/eligibility/growth/pruning behavior, seed, configuration, and results are **MISSING / UNVERIFIED**.

### Fresh verification in this checkout

Dependency probe:

```text
pytest: MISSING
numpy: MISSING
torch: MISSING
scipy: MISSING
```

The requested pytest attempt produced:

```text
$ python -m pytest -q
/usr/bin/python: No module named pytest
```

**Raw pytest pass/fail counts and failing test names for a fresh run: MISSING / UNVERIFIED**; pytest is unavailable and there is no visible test directory or project test configuration. Archived experiment scripts were attempted directly; each stopped at its unavailable first-party import, so no embedded test ran:

```text
$ python archive/legacy_experiments/cell_33_nie_core_v1_pytorch.py
Traceback (most recent call last):
  File "/home/runner/work/Genesis-lab-/Genesis-lab-/archive/legacy_experiments/cell_33_nie_core_v1_pytorch.py", line 42, in <module>
    import torch
ModuleNotFoundError: No module named 'torch'
exit status: 1

$ python archive/legacy_experiments/cell_35_nie_batch2_v2_29tests.py
Traceback (most recent call last):
  File "/home/runner/work/Genesis-lab-/Genesis-lab-/archive/legacy_experiments/cell_35_nie_batch2_v2_29tests.py", line 47, in <module>
    import torch
ModuleNotFoundError: No module named 'torch'
exit status: 1

$ python archive/legacy_experiments/cell_32_nie_exp006_integrated_learning_memory.py
Traceback (most recent call last):
  File "/home/runner/work/Genesis-lab-/Genesis-lab-/archive/legacy_experiments/cell_32_nie_exp006_integrated_learning_memory.py", line 21, in <module>
    import numpy as np
ModuleNotFoundError: No module named 'numpy'
exit status: 1
```

These are environment/import failures, not failures of the embedded test cases. No dependency was installed. The in-progress GitHub Actions run was listed, but its job-log request returned HTTP 404; no CI result or CI test output is inferred from that.

## Deliverable I — Scientific and engineering gaps

### Observed gaps

- The source notebook, standalone modular sources referenced by the archived Batch 2 builds, and the reported 006R artifact/config/log are absent from this checkout.
- No dependency manifest or runnable repository pytest configuration is present. pytest, NumPy, PyTorch, and SciPy are unavailable in this execution environment.
- The archived v2 Batch 2 harness recorded a consolidation-interface `NameError`; the archived Experiment 006 run recorded a `240`-versus-`80` matrix dimension mismatch.
- The archived test logs report CUDA checks as not run because CUDA was unavailable. Current-checkout reruns and their results are unavailable due to missing dependencies.
- Seeds are visible for some archived runs (for example Core v1's default seed and Batch 2 quick-experiment seed `0`), but a reproducible 006R seed/config/log does not exist in the inspected files.

### Interpretation / hypotheses (not verified results)

- Archived checks of finite values, bounds, or deterministic outputs are evidence only for the logged configurations and runs; they do not establish numerical stability across configurations, devices, or seeds.
- The Experiment 006 shape mismatch and Batch 2 v2 `NameError` must be resolved and retested before relying on those paths. No fix is proposed in this audit.
- Single-seed “quick” experiment results are insufficient to estimate across-seed variability. Broader stability/generalization claims require preregistered configurations, multiple recorded seeds, baselines/controls, and fresh execution logs.

## Deliverable L — Proposed clean repository plan

**Proposal only; no directories or code are created by this report.** Keep the NumPy research path and PyTorch core separate while limiting the maintained surface:

```text
archive/                 # immutable extracted legacy scripts and text outputs
docs/                    # audit and design records
src/genesis/
  numpy_experiments.py   # NumPy baselines and experiment utilities
  torch_core.py          # PyTorch NIE Core v1
tests/
  test_numpy_experiments.py
  test_torch_core.py
experiments/
  run_baseline.py        # one reproducible runner; structured output per run
```

### Recommended Phase 1 first working milestone

After approval, establish a minimal offline-capable PyTorch Core v1 baseline: port only the 128-neuron ALIF core, add focused CPU tests for configuration, Dale's law, state/reset, deterministic seeds, and numerical failure handling, then run it in an environment with pinned NumPy/PyTorch/pytest dependencies. The runner should record seed, configuration/hyperparameters, environment, neuron/synapse counts, and raw test/results output in structured files. Keep NumPy experiments independent and defer Batch 2 and Experiment 006/006R until their sources and known failures are reconciled. Acceptance requires actual executed logs; archived output alone does not satisfy it.
