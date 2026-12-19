
# ================================================================
# NEURAL INTELLIGENCE ENGINE
# EXPERIMENT 001 — RECURRENT SPIKING NEURAL CORE
# ================================================================

import numpy as np
import time

SEED = 42
rng = np.random.default_rng(SEED)

# ---------------- CONFIGURATION ----------------

N_NEURONS = 40
N_EXCITATORY = 32
N_INHIBITORY = 8

N_INPUT_CHANNELS = 16
DT = 1.0
TAU_MEMBRANE = 10.0
TAU_SYNAPSE = 5.0

THRESHOLD_INITIAL = 1.0
RESET_POTENTIAL = 0.0
REFRACTORY_PERIOD = 2

STDP_A_PLUS = 0.003
STDP_A_MINUS = 0.0032
TAU_TRACE = 12.0

MAX_WEIGHT = 4.0
MIN_WEIGHT = 0.0

TRAINING_EPOCHS = 15
STEPS_PER_TRIAL = 40

# ---------------- NEURAL CORE ----------------

class NeuralCore:

    def __init__(self, seed=42):

        self.rng = np.random.default_rng(seed)

        self.n = N_NEURONS
        self.exc = N_EXCITATORY
        self.inh = N_INHIBITORY

        self.threshold = np.full(
            self.n, THRESHOLD_INITIAL, dtype=float
        )

        self.v = np.zeros(self.n)
        self.synaptic_current = np.zeros(self.n)
        self.refractory = np.zeros(self.n)

        self.pre_trace = np.zeros(self.n)
        self.post_trace = np.zeros(self.n)

        # W[target, source]
        self.W = np.zeros((self.n, self.n))

        self.plastic_mask = np.zeros(
            (self.n, self.n), dtype=bool
        )

        self._initialize_connections()

        self.stdp_updates = 0
        self.total_spikes = 0
        self.total_steps = 0
        self.homeostasis_updates = 0

    # ---------------- CONNECTION INITIALIZATION ----------------

    def _initialize_connections(self):

        # Excitatory -> Excitatory
        for target in range(self.exc):
            for source in range(self.exc):

                if target == source:
                    continue

                if self.rng.random() < 0.12:

                    self.W[target, source] = (
                        self.rng.uniform(0.25, 0.65)
                    )

                    self.plastic_mask[target, source] = True

        # Excitatory -> Inhibitory
        for target in range(self.exc, self.n):
            for source in range(self.exc):

                if self.rng.random() < 0.35:
                    self.W[target, source] = (
                        self.rng.uniform(0.3, 0.7)
                    )

        # Inhibitory -> Excitatory
        for target in range(self.exc):
            for source in range(self.exc, self.n):

                if self.rng.random() < 0.45:
                    self.W[target, source] = (
                        -self.rng.uniform(0.5, 1.0)
                    )

    # ---------------- STATE RESET ----------------

    def reset_state(self):

        self.v.fill(0)
        self.synaptic_current.fill(0)
        self.refractory.fill(0)
        self.pre_trace.fill(0)
        self.post_trace.fill(0)

    # ---------------- STDP LEARNING ----------------

    def apply_stdp(self, spikes):

        # Previous presynaptic activity strengthens
        # a connection when the postsynaptic neuron fires.

        potentiation = (
            np.outer(spikes, self.pre_trace)
            * STDP_A_PLUS
        )

        # Previous postsynaptic activity weakens
        # a connection when the presynaptic neuron fires.

        depression = (
            np.outer(self.post_trace, spikes)
            * STDP_A_MINUS
        )

        delta = potentiation - depression

        delta *= self.plastic_mask

        if np.any(delta != 0):
            self.stdp_updates += int(
                np.count_nonzero(delta)
            )

        self.W += delta

        self.W[self.plastic_mask] = np.clip(
            self.W[self.plastic_mask],
            MIN_WEIGHT,
            MAX_WEIGHT
        )

        decay = np.exp(-DT / TAU_TRACE)

        self.pre_trace = (
            self.pre_trace * decay + spikes
        )

        self.post_trace = (
            self.post_trace * decay + spikes
        )

    # ---------------- LIF COMPUTATION ----------------

    def step(self, external_current, learn=True):

        # Synaptic current decay
        decay = np.exp(-DT / TAU_SYNAPSE)

        # Previous timestep spikes propagate through graph
        previous_spikes = getattr(
            self, "previous_spikes",
            np.zeros(self.n)
        )

        self.synaptic_current *= decay

        self.synaptic_current += (
            self.W @ previous_spikes
        )

        self.synaptic_current += external_current

        # Leaky integrate-and-fire membrane dynamics
        self.v += (
            -(self.v) + self.synaptic_current
        ) * (DT / TAU_MEMBRANE)

        self.refractory = np.maximum(
            0, self.refractory - DT
        )

        spikes = (
            (self.v >= self.threshold)
            & (self.refractory <= 0)
        ).astype(float)

        # Reset firing neurons
        self.v[spikes > 0] = RESET_POTENTIAL

        self.refractory[spikes > 0] = (
            REFRACTORY_PERIOD
        )

        # Plasticity uses actual neural spikes
        if learn:
            self.apply_stdp(spikes)
        else:
            decay_trace = np.exp(-DT / TAU_TRACE)
            self.pre_trace *= decay_trace
            self.post_trace *= decay_trace

        self.previous_spikes = spikes.copy()

        self.total_spikes += int(spikes.sum())
        self.total_steps += 1

        return spikes

    # ---------------- HOMEOSTATIC ADAPTATION ----------------

    def update_homeostasis(self, spike_counts, total_steps):

        if total_steps <= 0:
            return

        rates = spike_counts / (self.n * total_steps)

        target_rate = 0.025

        self.threshold += (
            0.03 * (rates - target_rate)
        )

        self.threshold = np.clip(
            self.threshold, 0.8, 1.5
        )

        self.homeostasis_updates += self.n

    # ---------------- INPUT ENCODING ----------------

    def encode_symbol(self, symbol):

        external = np.zeros(self.n)

        start = symbol * 4
        end = start + 4

        external[start:end] = 3.0

        return external

    # ---------------- ONE TRIAL ----------------

    def run_trial(self, symbol, learn=True):

        self.reset_state()

        counts = np.zeros(self.n)

        for t in range(STEPS_PER_TRIAL):

            if t < 8:
                external = self.encode_symbol(symbol)
            else:
                external = np.zeros(self.n)

            spikes = self.step(
                external,
                learn=learn
            )

            counts += spikes

        return counts


# ================================================================
# EXPERIMENT
# ================================================================

def run_experiment():

    print("=" * 65)
    print("NEURAL INTELLIGENCE ENGINE")
    print("EXPERIMENT 001 — RECURRENT NEURAL CORE")
    print("=" * 65)

    start_time = time.time()

    core = NeuralCore(SEED)

    symbols = ["A", "B", "C", "D"]

    # ---------------- INITIAL STATE ----------------

    initial_connections = np.count_nonzero(core.W)
    initial_weights = core.W.copy()

    print("\nINITIAL ARCHITECTURE")
    print("-" * 65)

    print("Total neurons:", core.n)
    print("Excitatory neurons:", core.exc)
    print("Inhibitory neurons:", core.inh)
    print("Initial connections:", initial_connections)

    # ---------------- BASELINE ----------------

    print("\nPHASE 1: BASELINE NEURAL ACTIVITY")
    print("-" * 65)

    baseline = {}

    for symbol_id, symbol in enumerate(symbols):

        counts = core.run_trial(
            symbol_id,
            learn=False
        )

        baseline[symbol] = counts

        print(
            f"Input {symbol} | "
            f"Total spikes: {int(counts.sum())} | "
            f"Non-input spikes: {int(counts[N_INPUT_CHANNELS:].sum())}"
        )

    # ---------------- UNSUPERVISED TRAINING ----------------

    print("\nPHASE 2: EXPERIENCE-BASED STDP LEARNING")
    print("-" * 65)

    for epoch in range(TRAINING_EPOCHS):

        epoch_counts = np.zeros(core.n)
        epoch_steps = 0

        for symbol_id in range(len(symbols)):

            counts = core.run_trial(
                symbol_id,
                learn=True
            )

            epoch_counts += counts
            epoch_steps += STEPS_PER_TRIAL

        core.update_homeostasis(
            epoch_counts,
            epoch_steps
        )

        if (epoch + 1) % 5 == 0:

            print(
                f"Epoch {epoch + 1:02d} | "
                f"Spikes: {int(epoch_counts.sum())} | "
                f"STDP updates: {core.stdp_updates}"
            )

    # ---------------- POST-TRAINING ----------------

    print("\nPHASE 3: POST-TRAINING ACTIVITY")
    print("-" * 65)

    after = {}

    for symbol_id, symbol in enumerate(symbols):

        counts = core.run_trial(
            symbol_id,
            learn=False
        )

        after[symbol] = counts

        print(
            f"Input {symbol} | "
            f"Total spikes: {int(counts.sum())} | "
            f"Non-input spikes: {int(counts[N_INPUT_CHANNELS:].sum())}"
        )

    # ---------------- LEARNING AUDIT ----------------

    weight_change = np.abs(
        core.W - initial_weights
    )

    changed_connections = np.count_nonzero(
        weight_change > 1e-9
    )

    final_connections = np.count_nonzero(core.W)

    print("\nPHASE 4: NETWORK AUDIT")
    print("-" * 65)

    print("Initial connections:", initial_connections)
    print("Final connections:", final_connections)

    print(
        "Changed synapses:",
        changed_connections
    )

    print(
        "Total STDP updates:",
        core.stdp_updates
    )

    print(
        "Homeostasis updates:",
        core.homeostasis_updates
    )

    print(
        "Total neural spikes:",
        core.total_spikes
    )

    print(
        "Total simulation steps:",
        core.total_steps
    )

    print(
        "Mean synaptic weight:",
        round(float(np.mean(
            np.abs(core.W[core.W != 0])
        )), 5) if final_connections else 0
    )

    print(
        "Mean threshold:",
        round(float(np.mean(core.threshold)), 5)
    )

    # ---------------- SYMBOL RESPONSE COMPARISON ----------------

    print("\nPHASE 5: NEURAL RESPONSE COMPARISON")
    print("-" * 65)

    for symbol in symbols:

        before = baseline[symbol]
        current = after[symbol]

        similarity = np.dot(before, current) / (
            np.linalg.norm(before)
            * np.linalg.norm(current)
            + 1e-9
        )

        print(
            f"{symbol} | "
            f"Before: {int(before.sum())} spikes | "
            f"After: {int(current.sum())} spikes | "
            f"Response similarity: {similarity:.4f}"
        )

    # ---------------- FINAL REPORT ----------------

    print("\n" + "=" * 65)
    print("EXPERIMENT 001 FINAL REPORT")
    print("=" * 65)

    print(
        "Recurrent connections:",
        "PRESENT" if initial_connections > 0 else "MISSING"
    )

    print(
        "Synaptic weight adaptation:",
        "OBSERVED" if changed_connections > 0 else "NOT OBSERVED"
    )

    print(
        "Excitatory neurons:",
        core.exc
    )

    print(
        "Inhibitory neurons:",
        core.inh
    )

    print(
        "Network stability:",
        "CHECK SPIKE COUNTS AND WEIGHT BOUNDS"
    )

    print(
        "Runtime:",
        round(time.time() - start_time, 3),
        "seconds"
    )

    print("=" * 65)
    print("EXPERIMENT 001 FINISHED")
    print("=" * 65)

    return core


# ---------------- RUN ----------------

NEURAL_CORE = run_experiment()
