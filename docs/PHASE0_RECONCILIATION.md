# Phase 0 Reconciliation — `Untitled2.ipynb`

> **Status:** Complete (Phase 0 only — stopped at approval gate before Phase 1).
> **Note on Scientific Terminology:** *Multilevel Digital Abiogenesis & Evolution (MDAE)* is a working research label, **not** an established theory. No claim of general intelligence, biological reproduction, or artificial life is made from any legacy artifact below.

---

## 1. Source Artifact & Extraction Provenance

| Item | Observed Value |
|---|---|
| Source notebook | `/content/drive/MyDrive/Colab Notebooks/Untitled2.ipynb` |
| File size | `1,766,722` bytes (~1.77 MB) |
| Notebook SHA-256 | `48867979560faf454b05dc90ae0d2552eb45fae71ba9b3f6eb4fdec4964b541c` |
| Format | `nbformat 4.0`, `36` cells (`[00]`–`[35]`), all `code` cells (`0` markdown cells) |
| Extracted scripts | `36` verbatim `.py` files in [`archive/legacy_experiments/`](file:///content/Genesis-lab-/archive/legacy_experiments/) (`0` `ast.parse` syntax failures) |
| Extracted text outputs | [`archive/legacy_outputs/untitled2_outputs.txt`](file:///content/Genesis-lab-/archive/legacy_outputs/untitled2_outputs.txt) (`172,488` bytes, `172,298` chars) |
| Extraction script | [`archive/extract_untitled2.py`](file:///content/Genesis-lab-/archive/extract_untitled2.py) |
| Base64 images stripped | `10` `image/png` payloads (`709,630` base64 chars); leak check `iVBORw0KGgo=False`, `data:image/=False` |
| Legacy Colab runtime (observed in cell outputs) | `torch 2.14.1+cpu \| CUDA available: False` |
| Current local environment (verified) | Python `3.13.18`, `Linux-6.6.159+-x86_64-with-glibc2.39`, `numpy 2.4.6`, `torch 2.14.1+cpu` (`cuda=False`), `scipy 1.16.3`, `pytest 9.2.0` |

> **Status Distinction:** Everything recorded in Sections 2–4 below as *Observed* comes directly from stored notebook cell source/outputs in `Untitled2.ipynb`. **None** of the extracted legacy `.py` files have been re-executed in this repository yet (Phase 0 is inspection & extraction only).

---

## 2. Explicit Status of Key Requested Checks

### A. NIE Neural Core v1 (128 neurons, PyTorch) — **OBSERVED (Cell 33)**
- File: [`cell_33_nie_core_v1_pytorch.py`](file:///content/Genesis-lab-/archive/legacy_experiments/cell_33_nie_core_v1_pytorch.py) (`1,139` lines, `execution_count=None`)
- Architecture (observed in output `A1`): `N=128 (E=102, I=26)`, `trainable params=18204`, ALIF neurons, Dale's law, heterogeneous time constants, surrogate gradient `1/(1+gamma|x|)^2`, bounded homeostasis.
- Stored test suite result (`torch 2.14.1+cpu | CUDA available: False`):
  - **`SUMMARY: 21 passed, 0 failed, 1 not run, of 22`**
  - Only `NOT RUN`: `H4 CUDA device` (`CUDA not available`).
  - Minor warning (stderr): `UserWarning` at line 1041 (`losses.append(float(loss))` on tensor with `requires_grad=True`).
  - Learning smoke test `G1` passed (`train loss 0.5736 -> 0.4085`, held-out phases `0.4031`, zero-pred `0.4994`, persistence `0.0636`); explicitly notes *plumbing/gradient path verified only, not evidence of generalization or intelligence*.

### B. NIE Batch 2 (37 tests?) — **PARTIALLY PRESENT; "37 TESTS" COUNT IS MISSING**
- **Two** generated single-file builds of `NIE Batch 2` (`nie_core_v1.py + nie_tasks.py + nie_batch2.py`, built externally by `build_colab_cell.py`, which is **not** in the notebook) exist at the end of `Untitled2.ipynb`:
  1. **Cell 34** — [`cell_34_nie_batch2_v1_22tests.py`](file:///content/Genesis-lab-/archive/legacy_experiments/cell_34_nie_batch2_v1_22tests.py) (`3,203` lines, `execution_count=None`)
     - Embedded module SHA-256 headers: `nie_core_v1.py` `535fef9a...`, `nie_tasks.py` `8213b4a5...`, `nie_batch2.py` `ce8f9444...`
     - NumPy task/data self-tests: **7 passed** (`[PASS]` x7).
     - Batch 2 tests: **`SUMMARY: 20 passed, 2 partial (some sub-check NOT RUN), 0 failed of 22`** (`21 device` CPU OK / CUDA not run; `22 Core v1 regression suite` 22 re-executed, 0 failures, H4 CUDA not run).
     - Experiments (`profile=quick, seeds=[0], iters=40`, uses `n_neurons=64` via `make_core_config`): E1 `SUPPORTED (indicative, n=1)`, E2 `NOT SUPPORTED`, E3 `NOT SUPPORTED`, E4a protocol reported, E4b `SUPPORTED (indicative, n=1)`, E5 `INCONCLUSIVE`.
     - Minor stderr warning: `UserWarning` on `float(F.softplus(...))` at line 2701.
  2. **Cell 35** — [`cell_35_nie_batch2_v2_29tests.py`](file:///content/Genesis-lab-/archive/legacy_experiments/cell_35_nie_batch2_v2_29tests.py) (`3,572` lines, `execution_count=1`)
     - Embedded module SHA-256 headers: `nie_core_v1.py` `535fef9a...` (identical), `nie_tasks.py` `8213b4a5...` (identical), `nie_batch2.py` `f9d584a2...` (updated).
     - NumPy task/data self-tests: **7 passed** (`[PASS]` x7).
     - Batch 2 tests: **`SUMMARY: 26 passed, 2 partial (some sub-check NOT RUN), 1 failed of 29`**
       - **FAILURE:** `[FAIL] 16 consolidation interface — NameError: name 'system' is not defined (line 2294)` (typo: `trainable_parameters(system)` instead of `trainable_parameters(self.system)` in Cell 35 line 2294).
       - Note in stored output: `"Some tests FAILED -- experiment results above are not trustworthy until they pass."`
       - New tests added vs Cell 34: `23` through `29` (eval-only meta, episode/batch isolation, store swap control, validation verdict logic, training reproducibility, dtype/device consistency, validation protocol smoke) — all passed.
     - Minor stderr warning: `UserWarning` on `float(F.softplus(...))` at line 2895.
- **Explicit Finding on "37 tests":** **MISSING / NOT FOUND.** No 37-test suite or summary appears in `Untitled2.ipynb`. Actual test totals present are:
  - Cell 33 (`NIE Core v1`): **22** tests (`21` passed, `0` failed, `1` not run).
  - Cell 34 (`NIE Batch 2` v1): **7** task self-tests + **22** Batch 2 tests (29 total, or 51 counting Core v1 regression re-run).
  - Cell 35 (`NIE Batch 2` v2): **7** task self-tests + **29** Batch 2 tests (**36** total, or 58 counting Core v1 regression re-run), with **1 known failure** (test `16`).
- **Missing external source files:** The standalone modular sources referenced by the header (`build_colab_cell.py`, `nie_core_v1.py`, `nie_tasks.py`, `nie_batch2.py`) are not present as separate files in the repo or notebook (only concatenated inside Cells 34 and 35).

### C. Experiment 006R — **MISSING**
- **Explicit Finding:** `Experiment 006R` does **not** exist anywhere in `Untitled2.ipynb` (neither in cell source nor in outputs).
- Only `NIE Experiment 006` (Cell 32) exists, and its stored run **crashed** during `MODE: OFF` with:
  ```
  ValueError: matmul: Input operand 1 has a mismatch in its core dimension 0, with gufunc signature (n?,k),(k,m?)->(n?,m?) (size 240 is different from 80)
  ```
  at `core.readout_W @ features + core.readout_bias` (lines 408–411 of Cell 32).
- Note: A regex search for `006\s*R` produced a single false-positive hit on the string `"EXPERIMENT 006 REPORT"` in Cell 32.

---

## 3. Complete Cell-by-Cell Inventory (`Untitled2.ipynb`)

All 36 cells passed `ast.parse()` syntax validation after extraction. `ec` = notebook `execution_count`. `img` = stripped `image/png` payloads.

### Group A — SYNAPSE OS (Cells 00–23)

| Cell | Extracted File | Lines | Source SHA-256 (12) | `ec` | `img` | `err` | Observed Scope |
|---:|---|---:|---|---:|---:|---:|---|
| 00 | [`cell_00_synapse_exp001_lif_neuron.py`](file:///content/Genesis-lab-/archive/legacy_experiments/cell_00_synapse_exp001_lif_neuron.py) | 36 | `fda09641eb3b` | `None` | 0 | 0 | Exp 001: Single LIF spiking neuron |
| 01 | [`cell_01_synapse_exp002_multi_neuron.py`](file:///content/Genesis-lab-/archive/legacy_experiments/cell_01_synapse_exp002_multi_neuron.py) | 110 | `59966b569e14` | `None` | 1 | 0 | Exp 002: Multi-neuron synaptic network |
| 02 | [`cell_02_synapse_exp003_stdp.py`](file:///content/Genesis-lab-/archive/legacy_experiments/cell_02_synapse_exp003_stdp.py) | 156 | `59467078b149` | `None` | 1 | 0 | Exp 003: Spike-timing-dependent plasticity (STDP) |
| 03 | [`cell_03_synapse_exp004_stdp_network.py`](file:///content/Genesis-lab-/archive/legacy_experiments/cell_03_synapse_exp004_stdp_network.py) | 284 | `2243c34c3218` | `None` | 1 | 0 | Exp 004: STDP-integrated multi-neuron network |
| 04 | [`cell_04_synapse_exp005_weight_stability.py`](file:///content/Genesis-lab-/archive/legacy_experiments/cell_04_synapse_exp005_weight_stability.py) | 120 | `987c5bb973e4` | `None` | 1 | 0 | Exp 005: Synaptic stability & weight regulation |
| 05 | [`cell_05_synapse_exp006_ane.py`](file:///content/Genesis-lab-/archive/legacy_experiments/cell_05_synapse_exp006_ane.py) | 320 | `e77d9caf6fc5` | `None` | 1 | 0 | Exp 006: Adaptive Neural Expansion (ANE), seed `42` |
| 06 | [`cell_06_synapse_exp007_structural_plasticity.py`](file:///content/Genesis-lab-/archive/legacy_experiments/cell_06_synapse_exp007_structural_plasticity.py) | 536 | `3aef4849a135` | `None` | 2 | 0 | Exp 007: Adaptive structural plasticity, seed `42` |
| 07 | [`cell_07_synapse_exp008_pruning_optimization.py`](file:///content/Genesis-lab-/archive/legacy_experiments/cell_07_synapse_exp008_pruning_optimization.py) | 433 | `990a2f1782e9` | `None` | 2 | 0 | Exp 008: Connection removal & optimization, seed `42` |
| 08 | [`cell_08_synapse_exp009_forgetting.py`](file:///content/Genesis-lab-/archive/legacy_experiments/cell_08_synapse_exp009_forgetting.py) | 151 | `f3a039e19ae2` | `None` | 1 | 0 | Exp 009: Continual learning & catastrophic forgetting, seed `42` |
| 09 | [`cell_09_synapse_exp010_population_growth.py`](file:///content/Genesis-lab-/archive/legacy_experiments/cell_09_synapse_exp010_population_growth.py) | 308 | `82422c6a7bf1` | `None` | 0 | 0 | Exp 010: Dynamic neural population growth v1 (LIF), seed `42` |
| 10 | [`cell_10_synapse_exp010b_resource_constrained_growth.py`](file:///content/Genesis-lab-/archive/legacy_experiments/cell_10_synapse_exp010b_resource_constrained_growth.py) | 366 | `dff44e27fe11` | `None` | 0 | 0 | Exp 010B: Population growth under resource constraints (10 trials) |
| 11 | [`cell_11_synapse_exp010c_a_lif_calibration.py`](file:///content/Genesis-lab-/archive/legacy_experiments/cell_11_synapse_exp010c_a_lif_calibration.py) | 221 | `fdf5d689c89e` | `None` | 0 | 0 | Exp 010C-A: LIF calibration & recognition verification |
| 12 | [`cell_12_synapse_exp010c_a2_lif_calibration_corrected.py`](file:///content/Genesis-lab-/archive/legacy_experiments/cell_12_synapse_exp010c_a2_lif_calibration_corrected.py) | 215 | `8b7f0bc3e1a1` | `None` | 0 | 0 | Exp 010C-A2: Corrected LIF calibration & recognition |
| 13 | [`cell_13_synapse_exp010c_b_recognition_robustness.py`](file:///content/Genesis-lab-/archive/legacy_experiments/cell_13_synapse_exp010c_b_recognition_robustness.py) | 331 | `f70548823ec7` | `None` | 0 | 0 | Exp 010C-B: Recognition robustness test |
| 14 | [`cell_14_synapse_exp010c_c_recognition_decision.py`](file:///content/Genesis-lab-/archive/legacy_experiments/cell_14_synapse_exp010c_c_recognition_decision.py) | 242 | `41daab436c69` | `None` | 0 | 0 | Exp 010C-C: Recognition decision analysis |
| 15 | [`cell_15_synapse_exp010c_d_false_acceptance_saturation.py`](file:///content/Genesis-lab-/archive/legacy_experiments/cell_15_synapse_exp010c_d_false_acceptance_saturation.py) | 294 | `c1e30f1ad197` | `None` | 0 | 0 | Exp 010C-D: False acceptance & spike saturation analysis |
| 16 | [`cell_16_synapse_exp010c_e_temporal_resolution.py`](file:///content/Genesis-lab-/archive/legacy_experiments/cell_16_synapse_exp010c_e_temporal_resolution.py) | 290 | `f083f3ade0eb` | `None` | 0 | 0 | Exp 010C-E: Temporal resolution & spike precision |
| 17 | [`cell_17_synapse_exp010c_f_temporal_vs_spike_count.py`](file:///content/Genesis-lab-/archive/legacy_experiments/cell_17_synapse_exp010c_f_temporal_vs_spike_count.py) | 327 | `9969735b8338` | `None` | 0 | 0 | Exp 010C-F: Temporal vs spike-count encoding |
| 18 | [`cell_18_synapse_exp010b_r_growth_validation_corrected.py`](file:///content/Genesis-lab-/archive/legacy_experiments/cell_18_synapse_exp010b_r_growth_validation_corrected.py) | 376 | `df08fa2d0f86` | `None` | 0 | 0 | Exp 010B-R: Corrected population growth validation |
| 19 | [`cell_19_synapse_exp010b_s_multiseed_growth.py`](file:///content/Genesis-lab-/archive/legacy_experiments/cell_19_synapse_exp010b_s_multiseed_growth.py) | 450 | `f2472413b2aa` | `None` | 0 | 0 | Exp 010B-S: Multi-seed growth & cost validation (`[11,22,33,44,55]`) |
| 20 | [`cell_20_synapse_exp011a_signal_propagation.py`](file:///content/Genesis-lab-/archive/legacy_experiments/cell_20_synapse_exp011a_signal_propagation.py) | 198 | `8b641bc61125` | `None` | 0 | 0 | Exp 011A: Connected SNN signal propagation |
| 21 | [`cell_21_synapse_exp011b_weight_sensitivity.py`](file:///content/Genesis-lab-/archive/legacy_experiments/cell_21_synapse_exp011b_weight_sensitivity.py) | 168 | `0df23ab133f4` | `None` | 0 | 0 | Exp 011B: Synaptic weight sensitivity & propagation |
| 22 | [`cell_22_synapse_exp011c_activity_dependent_learning.py`](file:///content/Genesis-lab-/archive/legacy_experiments/cell_22_synapse_exp011c_activity_dependent_learning.py) | 257 | `8d7efdbe3a9b` | `None` | 0 | 0 | Exp 011C: Activity-dependent synaptic learning (STDP) |
| 23 | [`cell_23_synapse_unified_exp002_architecture.py`](file:///content/Genesis-lab-/archive/legacy_experiments/cell_23_synapse_unified_exp002_architecture.py) | 1,439 | `a6e9acd4b582` | `None` | 0 | 0 | Unified Exp 002: I/H/O LIF (`INITIAL_HIDDEN=4`, `MAX_HIDDEN=24`), STDP, replay/reproduction, seeds `[11,22,33]` |

### Group B — NIE NumPy (Cells 24–32)

| Cell | Extracted File | Lines | Source SHA-256 (12) | Neurons (E/I) | Seeds | `err` | Observed Outcome in Stored Log |
|---:|---|---:|---|---|---|---:|---|
| 24 | [`cell_24_nie_exp001_recurrent_core.py`](file:///content/Genesis-lab-/archive/legacy_experiments/cell_24_nie_exp001_recurrent_core.py) | 516 | `48561ffa14d7` | 40 (32E/8I) | `42` | 0 | Recurrent LIF core executed (0.252s); weight adaptation observed |
| 25 | [`cell_25_nie_exp002_learning_stability.py`](file:///content/Genesis-lab-/archive/legacy_experiments/cell_25_nie_exp002_learning_stability.py) | 591 | `28d2871a3d0d` | 48 (36E/12I) | `[11,22,33]` | 0 | STDP ON `0.82093 ± 0.12713` vs OFF `0.00000` (OFF was silent, 0.0 rate) |
| 26 | [`cell_26_nie_exp002r_controlled_learning.py`](file:///content/Genesis-lab-/archive/legacy_experiments/cell_26_nie_exp002r_controlled_learning.py) | 861 | `847f875d8119` | 48 (36E/12I) | `[11,22,33]` | 0 | 2×2 STDP×Homeostasis controls; homeostasis needed for non-silent firing (~0.072–0.075 rate) |
| 27 | [`cell_27_nie_exp003_sequence_delayed_recall.py`](file:///content/Genesis-lab-/archive/legacy_experiments/cell_27_nie_exp003_sequence_delayed_recall.py) | 906 | `e645bce380c1` | 64 (48E/16I) | `[11,22,33]` | 0 | `AAB`/`BAB` immediate above chance (STDP ON=OFF); timing gen `0.5021`, delayed recall `0.5000` (chance) |
| 28 | [`cell_28_nie_exp004_persistent_memory.py`](file:///content/Genesis-lab-/archive/legacy_experiments/cell_28_nie_exp004_persistent_memory.py) | 917 | `1a919bda4dc0` | 64 (48E/16I) | `[11,22,33]` | 0 | All conditions (immediate, timing, delay 30/60) at `0.5` chance; STDP changed weights `[50,59,73]` without behavioral gain |
| 29 | [`cell_29_nie_exp004r_core_activation_memory.py`](file:///content/Genesis-lab-/archive/legacy_experiments/cell_29_nie_exp004r_core_activation_memory.py) | 989 | `a1a4039b518d` | 80 (64E/16I) | `[11,22,33]` | 0 | `RESULT: HOMEOSTASIS CALIBRATION FAILURE` (threshold saturation; immediate & delayed memory failed) |
| 30 | [`cell_30_nie_exp004s_observability_homeostasis.py`](file:///content/Genesis-lab-/archive/legacy_experiments/cell_30_nie_exp004s_observability_homeostasis.py) | 914 | `967f338d6cf7` | 80 (64E/16I) | `[11,22,33]` | 0 | Numerical, STDP-OFF, frozen-homeostasis checks `PASS`; delay 0/10/30/60 `BA=1.000` (OFF & ON) |
| 31 | [`cell_31_nie_exp005_integrated_validation.py`](file:///content/Genesis-lab-/archive/legacy_experiments/cell_31_nie_exp005_integrated_validation.py) | 1,217 | `d013fb3eb0dc` | 80→96 (64E/16I init) | `[11,22,33]` | 0 | Structural checks `PASS`; delay 0 `BA=1.000`, delays 10/30/60 `BA=0.500`; STDP ON continual acc drop `0.500` vs OFF `0.000` |
| 32 | [`cell_32_nie_exp006_integrated_learning_memory.py`](file:///content/Genesis-lab-/archive/legacy_experiments/cell_32_nie_exp006_integrated_learning_memory.py) | 679 | `9ef1f1f58410` | 80 (64E/16I init) | `[11,22,33]` | **1** | **FAILED:** `ValueError` shape mismatch (`240` vs `80`) at `core.readout_W @ features` |

### Group C — NIE PyTorch Core v1 & Batch 2 (Cells 33–35)

| Cell | Extracted File | Lines | Source SHA-256 (12) | Neurons (E/I) | `ec` | `err` | Observed Stored Test Summary |
|---:|---|---:|---|---|---:|---:|---|
| 33 | [`cell_33_nie_core_v1_pytorch.py`](file:///content/Genesis-lab-/archive/legacy_experiments/cell_33_nie_core_v1_pytorch.py) | 1,139 | `3a089fc9e131` | 128 (102E/26I) | `None` | 0 | `21 passed, 0 failed, 1 not run, of 22` (`H4 CUDA` not run) |
| 34 | [`cell_34_nie_batch2_v1_22tests.py`](file:///content/Genesis-lab-/archive/legacy_experiments/cell_34_nie_batch2_v1_22tests.py) | 3,203 | `1d45a5ab63df` | 128 (core tests) / 64 (exp helper) | `None` | 0 | 7 task self-tests pass; `20 passed, 2 partial, 0 failed of 22` + quick exps |
| 35 | [`cell_35_nie_batch2_v2_29tests.py`](file:///content/Genesis-lab-/archive/legacy_experiments/cell_35_nie_batch2_v2_29tests.py) | 3,572 | `5f37065d17b6` | 128 (core tests) / 64 (exp helper) | `1` | 0* | 7 task self-tests pass; `26 passed, 2 partial, 1 failed of 29` (`16` NameError) + quick exps |

*\*Cell 35 caught test `16`'s `NameError` inside the test runner harness, so Jupyter recorded `0` cell-level error outputs even though the suite reported `1 failed`.*

---

## 4. Verified vs. Missing / Open Items Summary

| Category | Status | Details |
|---|---|---|
| SYNAPSE OS (Exp 001–011C + Unified Exp 002) | **Observed & Extracted** | Cells 00–23 extracted verbatim, 10 PNG plots stripped cleanly |
| NIE NumPy (Exp 001–005) | **Observed & Extracted** | Cells 24–31 extracted verbatim; neuron counts range 40→80 (up to 96 with growth) |
| NIE NumPy Exp 006 | **Observed (Crashed)** | Cell 32 crashes on `ValueError` (240 vs 80 feature/readout dimension mismatch) |
| NIE Experiment 006R | **Missing** | Not present anywhere in `Untitled2.ipynb` |
| NIE Core v1 (128-neuron PyTorch ALIF) | **Observed & Extracted** | Cell 33: 21 passed, 0 failed, 1 not run (`H4 CUDA`), of 22 |
| NIE Batch 2 (v1 & v2 builds) | **Observed & Extracted (with 1 bug in v2)** | Cell 34 (22 tests, 0 failed); Cell 35 (29 tests, 1 failed: test `16` `NameError: system`) |
| NIE Batch 2 ("37 tests") | **Missing** | No 37-test suite exists in `Untitled2.ipynb` (max is 7 task + 29 Batch 2 = 36) |
| `build_colab_cell.py` & split modules (`nie_core_v1.py`, `nie_tasks.py`, `nie_batch2.py`) | **Missing as standalone files** | Only embedded concatenated copies exist inside Cells 34 and 35 |
| Re-execution in local repo | **Planned (Phase 1)** | Not executed during Phase 0; requires approval |
| Raw `.ipynb` committed to Git | **Excluded by policy** | Only `.py` scripts, text outputs, and Markdown docs are created |

---

## 5. Proposed Minimal Phase 1 Folder Layout (*Planned — Awaiting Approval*)

```text
Genesis-lab-/
├── AGENTS.md
├── README.md
├── archive/
│   ├── extract_untitled2.py          # Phase 0 extraction utility
│   ├── legacy_experiments/           # 36 verbatim cells from Untitled2.ipynb
│   └── legacy_outputs/
│       └── untitled2_outputs.txt     # Stripped text-only outputs (no base64)
├── docs/
│   └── PHASE0_RECONCILIATION.md      # This document
├── src/
│   └── genesis/
│       ├── __init__.py
│       ├── core.py                   # Extracted & cleaned NIE Core v1 (128-neuron ALIF, Dale's law)
│       ├── tasks.py                  # Extracted nie_tasks.py (only if Batch 2 follows)
│       └── batch2.py                 # Optional in Phase 1b: extracted nie_batch2.py with test 16 fix
├── tests/
│   ├── test_core_v1.py               # Pytest port of the 22 Core v1 tests (CPU-deterministic)
│   └── test_batch2.py                # Optional in Phase 1b: Pytest port of Batch 2 tests (29 checks)
└── experiments/
    └── run_core_v1_baseline.py       # Reproducible runner writing JSON + Markdown metrics log
```

*(Strictly offline, Python/NumPy/PyTorch/pytest only; no web UI, no dashboards, no API wrappers, no Rust acceleration yet.)*

---

## 6. First Reproducible Phase 1 Target (*Planned — Awaiting Approval*)

1. **Primary Target (Phase 1a — minimal & self-contained):**
   - Port `NIE Neural Core v1` (`128` neurons: `102E / 26I`, ALIF, Dale's law, heterogeneous time constants, surrogate gradients, bounded homeostasis) cleanly from [`cell_33_nie_core_v1_pytorch.py`](file:///content/Genesis-lab-/archive/legacy_experiments/cell_33_nie_core_v1_pytorch.py) into `src/genesis/core.py` (fixing only the `float(loss.detach())` stderr warning if approved, keeping math identical).
   - Port the 22 Core v1 checks into `pytest` under `tests/test_core_v1.py` (marking `H4 CUDA` as `pytest.mark.skipif(not torch.cuda.is_available(), ...)`).
   - Add `experiments/run_core_v1_baseline.py` to record exact environment metadata, random seed, neuron/synapse/param counts, test pass/fail/skip counts, and `G1` smoke-test numbers into structured JSON + Markdown under `experiments/runs/`.
   - **Acceptance criterion:** `pytest tests/test_core_v1.py` reproduces **21 passed, 0 failed, 1 skipped** offline on CPU with reproducible hashes/seeds and zero fabricated metrics.
2. **Optional Follow-on (Phase 1b — after 1a is green):**
   - Unbundle `nie_tasks.py` and `nie_batch2.py` from [`cell_35_nie_batch2_v2_29tests.py`](file:///content/Genesis-lab-/archive/legacy_experiments/cell_35_nie_batch2_v2_29tests.py), fix the single verified bug in test `16` (`system` → `self.system` at Cell 35 line 2294), and run `pytest` across the 7 task self-tests + 29 Batch 2 tests to establish an uncorrupted baseline before touching `E1–E5` or repairing `Exp 006`.

---

## 7. Approval Gate

Phase 0 is complete. **No `src/`, `tests/`, or `experiments/` files have been created yet.** Waiting for user confirmation before starting Phase 1.
