# AGENTS.md — GENESIS Research & Engineering Directive

## 1. Project Identity
- **Project:** GENESIS (Computational Origins of Life & Evolution)
- **Scientific Direction:** Multilevel Digital Abiogenesis & Evolution (MDAE) — working research label, NOT an established theory.
- **Goal:** Build a modular, reproducible, privately controlled native neural and artificial-life research engine.
- **Strict Separation:** GENESIS Native Neural Engine must stay strictly separate from any future Multi-AI Orchestrator. Never treat external LLMs as native neural intelligence.

## 2. Core Rules (Non-Negotiable)
1. **Evidence Only:** Never claim tests passed or intelligence/artificial life was achieved without real executed logs and reproducible outputs.
2. **Zero Fabrication:** Never invent missing metrics, datasets, or test counts. Report missing artifacts explicitly.
3. **Separate Status:** Clearly distinguish *Observed* (verified in logs), *Implemented* (tested code), and *Planned/Hypothesized*.
4. **No Premature Bloat:** No web dashboards, 3D UIs, Vercel hosting, or paid API wrappers in Phases 0–2. Core engine must run 100% offline-capable.
5. **Reproducibility:** Log random seeds, hyperparameters, neuron/synapse counts, environment info, and structured JSON/Markdown outputs.
6. **Approval Gate:** Present inspection findings and plan first; wait for user approval before major multi-file code changes.

## 3. Prior Research to Reconcile (Phase 0)
- Source notebook: `/content/drive/MyDrive/Colab Notebooks/Untitled2.ipynb`
- Known contents to extract & verify:
  - **SYNAPSE OS (Exp 001–011C + Unified Exp 002):** LIF, STDP, pruning, forgetting, dynamic growth, episodic replay.
  - **NIE NumPy (Exp 001–006):** 40 to 80 neuron E/I recurrent cores, paired STDP ON/OFF, sequence tasks (`AAB` vs `BAB`), delayed recall, controlled growth.
  - **NIE Neural Core v1 (PyTorch):** 128-neuron (`102E/26I`) ALIF core, Dale's law, surrogate gradients, homeostasis, integrated test suite.
- Verify explicitly whether `NIE Batch 2` (37 tests) and `Experiment 006R` exist at the end of `Untitled2.ipynb` or are missing.

## 4. Tech & Structure Policy
- **Language:** Python (`numpy`, `torch`, `scipy`, `pytest`) for research & Core v1. Rust (`PyO3`) acceleration only after math baselines are validated.
- **Folders:** `archive/` (extracted legacy scripts + stripped text outputs, no base64 images), `docs/`, `src/genesis/`, `experiments/`, `tests/`.
- **Git Rule:** Never commit raw `.ipynb` files with heavy base64 images.
