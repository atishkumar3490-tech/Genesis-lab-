
# ================================================================
# NIE — EXPERIMENT 003
# CONTROLLED NEURAL SEQUENCE LEARNING + DELAYED RECALL
# One-cell Google Colab implementation
#
# Tests:
# 1. Recurrent LIF spiking core
# 2. STDP ON vs STDP OFF (paired initial networks)
# 3. Per-neuron homeostasis during learning, then frozen
# 4. AB vs BA sequence discrimination
# 5. Held-out timing generalization
# 6. Delayed neural activity / recall test
# 7. Multiple seeds, balanced accuracy, confusion matrices
#
# IMPORTANT:
# - No LLM, Transformer, pretrained model or external AI.
# - Sequence labels are NOT used by the STDP learning rule.
# - The readout is a separate measurement/decoder.
# - This is a research simulation, not a claim of intelligence.
# ================================================================

import numpy as np
import time
from dataclasses import dataclass

START_TIME = time.time()

# -----------------------------
# 1. EXPERIMENT CONFIGURATION
# -----------------------------

SEEDS = [11, 22, 33]

N_E = 48
N_I = 16
N = N_E + N_I

TRAIN_TRIALS = 240
READOUT_TRIALS_PER_CLASS = 60
TEST_TRIALS_PER_CLASS = 80

DT = 1.0
TAU_MEM = 20.0
TAU_SYNAPSE = 5.0
TAU_TRACE = 20.0

BASE_THRESHOLD = 1.0
THRESHOLD_MIN = 0.65
THRESHOLD_MAX = 1.65

HOMEOSTASIS_TARGET = 0.075
HOMEOSTASIS_RATE = 0.0008

STDP_RATE = 0.0015
STDP_W_MIN = 0.0
STDP_W_MAX = 0.45

INPUT_AMPLITUDE = 2.0
PULSE_DURATION_TRAIN = 8
GAP_TRAIN = 8

DELAY_STEPS = 30
READOUT_WINDOW = 12

# -----------------------------
# 2. NETWORK
# -----------------------------

class NeuralCore:

    def __init__(self, seed, stdp_enabled=True):
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.stdp_enabled = stdp_enabled

        self.n = N
        self.n_e = N_E
        self.n_i = N_I

        # Recurrent connectivity:
        # W[target, source]
        self.W = np.zeros((self.n, self.n), dtype=np.float64)

        connection_probability = 0.18

        for target in range(self.n):
            for source in range(self.n):

                if target == source:
                    continue

                if self.rng.random() > connection_probability:
                    continue

                if source < self.n_e:
                    # Excitatory source
                    self.W[target, source] = self.rng.uniform(
                        0.04, 0.18
                    )
                else:
                    # Inhibitory source
                    self.W[target, source] = -self.rng.uniform(
                        0.08, 0.25
                    )

        # Only E -> E connections are plastic.
        self.plastic_mask = np.zeros_like(self.W, dtype=bool)
        self.plastic_mask[:self.n_e, :self.n_e] = (
            self.W[:self.n_e, :self.n_e] > 0
        )

        # Two fixed input channels: A and B.
        # These are input projections, not trainable readout weights.
        self.input_projection = np.zeros((self.n, 2))

        for symbol in range(2):
            selected = self.rng.choice(
                self.n_e, size=12, replace=False
            )
            self.input_projection[selected, symbol] = self.rng.uniform(
                0.7, 1.2, size=len(selected)
            )

            # A smaller projection to inhibitory neurons.
            selected_i = self.rng.choice(
                np.arange(self.n_e, self.n),
                size=3,
                replace=False
            )
            self.input_projection[selected_i, symbol] = self.rng.uniform(
                0.25, 0.55, size=len(selected_i)
            )

        self.threshold = np.full(self.n, BASE_THRESHOLD)

        self.reset_state()

        self.rate_trace = np.zeros(self.n)
        self.pre_trace = np.zeros(self.n)
        self.post_trace = np.zeros(self.n)

        self.homeostasis_enabled = True

        self.stdp_events = 0
        self.potentiation_total = 0.0
        self.depression_total = 0.0

        self.weight_before_learning = self.W.copy()

        self.total_spikes = 0
        self.excitatory_spikes = 0
        self.inhibitory_spikes = 0
        self.total_steps = 0

    def reset_state(self):
        self.v = np.zeros(self.n)
        self.synaptic_current = np.zeros(self.n)
        self.refractory = np.zeros(self.n, dtype=np.int32)

        self.pre_trace = np.zeros(self.n)
        self.post_trace = np.zeros(self.n)

    def set_learning(self, stdp=None, homeostasis=None):

        if stdp is not None:
            self.stdp_enabled = stdp

        if homeostasis is not None:
            self.homeostasis_enabled = homeostasis

    def step(self, external_input):

        # Synaptic current decay
        self.synaptic_current *= np.exp(-DT / TAU_SYNAPSE)

        # LIF membrane integration
        active = self.refractory <= 0

        self.v[~active] = 0.0
        self.refractory[~active] -= 1

        recurrent_input = self.W @ self.previous_spikes if hasattr(
            self, "previous_spikes"
        ) else np.zeros(self.n)

        self.synaptic_current += recurrent_input

        total_current = self.synaptic_current + external_input

        dv = (
            -(self.v) + total_current
        ) * (DT / TAU_MEM)

        self.v[active] += dv[active]

        spikes = (
            (self.v >= self.threshold) & active
        ).astype(np.float64)

        self.v[spikes > 0] = 0.0
        self.refractory[spikes > 0] = 2

        self.previous_spikes = spikes.copy()

        # Activity statistics
        self.total_spikes += int(spikes.sum())
        self.excitatory_spikes += int(spikes[:self.n_e].sum())
        self.inhibitory_spikes += int(spikes[self.n_e:].sum())
        self.total_steps += 1

        # Per-neuron firing-rate trace
        decay = np.exp(-DT / 100.0)
        self.rate_trace = (
            decay * self.rate_trace + (1.0 - decay) * spikes
        )

        # Homeostatic threshold adaptation
        if self.homeostasis_enabled:

            self.threshold += HOMEOSTASIS_RATE * (
                self.rate_trace - HOMEOSTASIS_TARGET
            )

            self.threshold = np.clip(
                self.threshold,
                THRESHOLD_MIN,
                THRESHOLD_MAX
            )

        # STDP traces
        self.pre_trace *= np.exp(-DT / TAU_TRACE)
        self.post_trace *= np.exp(-DT / TAU_TRACE)

        if self.stdp_enabled:

            # W[target, source]
            potentiation = np.outer(spikes, self.pre_trace)
            depression = np.outer(self.post_trace, spikes)

            delta = STDP_RATE * (
                potentiation - depression
            )

            delta *= self.plastic_mask

            positive = np.maximum(delta, 0.0)
            negative = np.minimum(delta, 0.0)

            self.potentiation_total += float(positive.sum())
            self.depression_total += float(-negative.sum())

            self.stdp_events += int(
                np.count_nonzero(np.abs(delta) > 0)
            )

            self.W += delta

            self.W[:self.n_e, :self.n_e] = np.clip(
                self.W[:self.n_e, :self.n_e],
                STDP_W_MIN,
                STDP_W_MAX
            )

        self.pre_trace += spikes
        self.post_trace += spikes

        return spikes

    def run_trial(
        self,
        sequence,
        pulse_duration=8,
        gap=8,
        delay=0,
        readout_window=12
    ):

        self.reset_state()

        recorded = []

        # Sequence has two symbols.
        total_sequence_steps = (
            pulse_duration * 2 + gap
        )

        for t in range(total_sequence_steps):

            external = np.zeros(self.n)

            if t < pulse_duration:
                external = (
                    INPUT_AMPLITUDE *
                    self.input_projection[:, sequence[0]]
                )

            elif pulse_duration + gap <= t < (
                2 * pulse_duration + gap
            ):
                external = (
                    INPUT_AMPLITUDE *
                    self.input_projection[:, sequence[1]]
                )

            spikes = self.step(external)
            recorded.append(spikes)

        # Delayed recall test:
        # No symbol input is supplied during this interval.
        if delay > 0:

            for _ in range(delay):
                spikes = self.step(np.zeros(self.n))
                recorded.append(spikes)

        recorded = np.asarray(recorded)

        # Measure only the final neural response window.
        window = recorded[-readout_window:]

        features = window.mean(axis=0)

        return features, recorded

    def statistics(self):

        rate = (
            self.total_spikes /
            max(1, self.n * self.total_steps)
        )

        silent_fraction = np.mean(
            self.rate_trace < 0.001
        )

        eligible = self.plastic_mask

        before = self.weight_before_learning[eligible]
        after = self.W[eligible]

        changed = int(
            np.count_nonzero(
                np.abs(after - before) > 1e-9
            )
        )

        return {
            "firing_rate": rate,
            "silent_fraction": silent_fraction,
            "total_spikes": self.total_spikes,
            "E_spikes": self.excitatory_spikes,
            "I_spikes": self.inhibitory_spikes,
            "stdp_events": self.stdp_events,
            "potentiation": self.potentiation_total,
            "depression": self.depression_total,
            "plastic_synapses_changed": changed,
            "plastic_synapses_total": int(eligible.sum()),
            "mean_plastic_weight": (
                float(after.mean()) if len(after) else 0.0
            ),
            "mean_threshold": float(self.threshold.mean()),
            "min_threshold": float(self.threshold.min()),
            "max_threshold": float(self.threshold.max())
        }


# -----------------------------
# 3. SEQUENCE DEFINITIONS
# -----------------------------

AB = (0, 1)
BA = (1, 0)

def balanced_sequence_order(rng, count):

    labels = np.array([0] * count + [1] * count)
    rng.shuffle(labels)

    return labels


# -----------------------------
# 4. TRAIN THE NEURAL CORE
# -----------------------------

def train_network(core, seed):

    rng = np.random.default_rng(seed + 10000)

    # Same number of AB and BA experiences.
    labels = balanced_sequence_order(rng, TRAIN_TRIALS // 2)

    for label in labels:

        sequence = AB if label == 0 else BA

        core.run_trial(
            sequence,
            pulse_duration=PULSE_DURATION_TRAIN,
            gap=GAP_TRAIN,
            delay=0,
            readout_window=READOUT_WINDOW
        )

    # Freeze homeostasis and STDP before evaluation.
    core.set_learning(
        stdp=False,
        homeostasis=False
    )

    return core.statistics()


# -----------------------------
# 5. SEPARATE READOUT / DECODER
# -----------------------------

def collect_features(
    core,
    seed,
    trials_per_class,
    pulse_duration,
    gap,
    delay
):

    rng = np.random.default_rng(seed)

    X = []
    y = []

    # Randomize order so the decoder cannot exploit trial order.
    labels = balanced_sequence_order(
        rng, trials_per_class
    )

    for label in labels:

        sequence = AB if label == 0 else BA

        features, _ = core.run_trial(
            sequence,
            pulse_duration=pulse_duration,
            gap=gap,
            delay=delay,
            readout_window=READOUT_WINDOW
        )

        X.append(features)
        y.append(label)

    return np.asarray(X), np.asarray(y)


def train_readout(X, y):

    # Standardize using readout-training data only.
    mean = X.mean(axis=0)
    std = X.std(axis=0) + 1e-6

    Xn = (X - mean) / std

    # Ridge regression with an intercept.
    X_aug = np.column_stack([
        Xn,
        np.ones(len(Xn))
    ])

    target = np.where(y == 0, -1.0, 1.0)

    regularization = 1.0

    identity = np.eye(X_aug.shape[1])
    identity[-1, -1] = 0.0

    weights = np.linalg.solve(
        X_aug.T @ X_aug + regularization * identity,
        X_aug.T @ target
    )

    return {
        "mean": mean,
        "std": std,
        "weights": weights
    }


def predict_readout(model, X):

    Xn = (
        X - model["mean"]
    ) / model["std"]

    X_aug = np.column_stack([
        Xn,
        np.ones(len(Xn))
    ])

    scores = X_aug @ model["weights"]

    return (scores >= 0).astype(int)


# -----------------------------
# 6. METRICS
# -----------------------------

def evaluate(y_true, y_pred):

    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))

    accuracy = (tp + tn) / max(1, len(y_true))

    recall_0 = tn / max(1, tn + fp)
    recall_1 = tp / max(1, tp + fn)

    balanced_accuracy = (
        recall_0 + recall_1
    ) / 2.0

    return {
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp
    }


# -----------------------------
# 7. RUN ONE SEED / ONE CONDITION
# -----------------------------

def run_condition(seed, stdp_enabled):

    # Paired seed: both conditions start from the same
    # initial random network and input projection.
    core = NeuralCore(
        seed=seed,
        stdp_enabled=stdp_enabled
    )

    core.set_learning(
        stdp=stdp_enabled,
        homeostasis=True
    )

    training_stats = train_network(
        core,
        seed
    )

    # ------------------------------------------------
    # Immediate readout calibration
    # ------------------------------------------------

    X_read, y_read = collect_features(
        core,
        seed + 20000,
        READOUT_TRIALS_PER_CLASS,
        pulse_duration=PULSE_DURATION_TRAIN,
        gap=GAP_TRAIN,
        delay=0
    )

    immediate_model = train_readout(
        X_read, y_read
    )

    # Independent immediate test set.
    X_test, y_test = collect_features(
        core,
        seed + 30000,
        TEST_TRIALS_PER_CLASS,
        pulse_duration=PULSE_DURATION_TRAIN,
        gap=GAP_TRAIN,
        delay=0
    )

    pred = predict_readout(
        immediate_model,
        X_test
    )

    immediate_metrics = evaluate(
        y_test, pred
    )

    # ------------------------------------------------
    # Held-out timing generalization
    # ------------------------------------------------
    # Readout is calibrated on normal timing.
    # It is tested on different timing.
    # ------------------------------------------------

    X_held, y_held = collect_features(
        core,
        seed + 40000,
        TEST_TRIALS_PER_CLASS,
        pulse_duration=6,
        gap=13,
        delay=0
    )

    held_pred = predict_readout(
        immediate_model,
        X_held
    )

    held_metrics = evaluate(
        y_held, held_pred
    )

    # ------------------------------------------------
    # Delayed recall
    # ------------------------------------------------
    # Train a separate readout on delayed calibration
    # samples, then evaluate on independent delayed
    # trials. The network receives no input during delay.
    # ------------------------------------------------

    X_delay_read, y_delay_read = collect_features(
        core,
        seed + 50000,
        READOUT_TRIALS_PER_CLASS,
        pulse_duration=PULSE_DURATION_TRAIN,
        gap=GAP_TRAIN,
        delay=DELAY_STEPS
    )

    delayed_model = train_readout(
        X_delay_read,
        y_delay_read
    )

    X_delay_test, y_delay_test = collect_features(
        core,
        seed + 60000,
        TEST_TRIALS_PER_CLASS,
        pulse_duration=PULSE_DURATION_TRAIN,
        gap=GAP_TRAIN,
        delay=DELAY_STEPS
    )

    delay_pred = predict_readout(
        delayed_model,
        X_delay_test
    )

    delayed_metrics = evaluate(
        y_delay_test,
        delay_pred
    )

    # Network health during all evaluations.
    final_stats = core.statistics()

    return {
        "training": training_stats,
        "immediate": immediate_metrics,
        "held_out": held_metrics,
        "delayed": delayed_metrics,
        "health": final_stats
    }


# -----------------------------
# 8. FULL EXPERIMENT
# -----------------------------

print("=" * 72)
print("NIE — EXPERIMENT 003")
print("CONTROLLED SEQUENCE LEARNING + DELAYED RECALL")
print("=" * 72)

print(f"Network: {N_E} excitatory + {N_I} inhibitory = {N} neurons")
print(f"Seeds: {SEEDS}")
print(f"Training trials per seed: {TRAIN_TRIALS}")
print("Conditions: STDP OFF vs STDP ON")
print("Homeostasis: ON during training, frozen during testing")
print("=" * 72)

all_results = {
    "STDP_OFF": [],
    "STDP_ON": []
}

for seed in SEEDS:

    print(f"\n\n########## SEED {seed} ##########")

    for enabled, name in [
        (False, "STDP_OFF"),
        (True, "STDP_ON")
    ]:

        print(f"\n--- CONDITION: {name} ---")

        result = run_condition(
            seed,
            enabled
        )

        all_results[name].append(result)

        tr = result["training"]
        im = result["immediate"]
        ho = result["held_out"]
        de = result["delayed"]
        health = result["health"]

        print("\nTRAINING / NETWORK")
        print(f"STDP events:              {tr['stdp_events']}")
        print(f"Potentiation:             {tr['potentiation']:.5f}")
        print(f"Depression:               {tr['depression']:.5f}")
        print(
            "Changed plastic synapses: "
            f"{tr['plastic_synapses_changed']}/"
            f"{tr['plastic_synapses_total']}"
        )
        print(
            f"Mean plastic weight:      "
            f"{tr['mean_plastic_weight']:.5f}"
        )
        print(
            f"Mean threshold:           "
            f"{tr['mean_threshold']:.5f}"
        )

        print("\nIMMEDIATE SEQUENCE TEST")
        print(f"Accuracy:                 {im['accuracy']:.4f}")
        print(
            f"Balanced accuracy:        "
            f"{im['balanced_accuracy']:.4f}"
        )
        print(
            f"Confusion [TN FP FN TP]:  "
            f"[{im['TN']} {im['FP']} {im['FN']} {im['TP']}]"
        )

        print("\nHELD-OUT TIMING TEST")
        print(f"Accuracy:                 {ho['accuracy']:.4f}")
        print(
            f"Balanced accuracy:        "
            f"{ho['balanced_accuracy']:.4f}"
        )

        print("\nDELAYED RECALL TEST")
        print(f"Delay steps:              {DELAY_STEPS}")
        print(f"Accuracy:                 {de['accuracy']:.4f}")
        print(
            f"Balanced accuracy:        "
            f"{de['balanced_accuracy']:.4f}"
        )

        print("\nNETWORK HEALTH")
        print(f"Firing rate:              {health['firing_rate']:.5f}")
        print(
            f"Silent fraction:           "
            f"{health['silent_fraction']:.5f}"
        )
        print(f"Excitatory spikes:        {health['E_spikes']}")
        print(f"Inhibitory spikes:        {health['I_spikes']}")


# -----------------------------
# 9. AGGREGATE RESULTS
# -----------------------------

def aggregate(condition, metric_group, metric):

    values = np.array([
        result[metric_group][metric]
        for result in all_results[condition]
    ], dtype=float)

    return values.mean(), values.std(ddof=0), values


print("\n\n" + "=" * 72)
print("FINAL AGGREGATE REPORT")
print("=" * 72)

for metric_group, metric_name in [
    ("immediate", "IMMEDIATE"),
    ("held_out", "HELD-OUT TIMING"),
    ("delayed", "DELAYED RECALL")
]:

    print(f"\n{metric_name}")

    for condition in ["STDP_OFF", "STDP_ON"]:

        mean, std, values = aggregate(
            condition,
            metric_group,
            "balanced_accuracy"
        )

        print(
            f"{condition:10s}: "
            f"{mean:.4f} ± {std:.4f} "
            f"| per-seed={np.round(values, 4)}"
        )

    off_mean, _, _ = aggregate(
        "STDP_OFF", metric_group, "balanced_accuracy"
    )

    on_mean, _, _ = aggregate(
        "STDP_ON", metric_group, "balanced_accuracy"
    )

    print(
        f"STDP effect (ON - OFF): {on_mean - off_mean:+.4f}"
    )


# -----------------------------
# 10. FINAL SCIENTIFIC CHECKS
# -----------------------------

print("\n\n" + "=" * 72)
print("SCIENTIFIC INTERPRETATION")
print("=" * 72)

chance_level = 0.50

for metric_group, metric_name in [
    ("immediate", "Immediate sequence discrimination"),
    ("held_out", "Held-out timing generalization"),
    ("delayed", "Delayed recall")
]:

    off_mean, off_std, off_values = aggregate(
        "STDP_OFF",
        metric_group,
        "balanced_accuracy"
    )

    on_mean, on_std, on_values = aggregate(
        "STDP_ON",
        metric_group,
        "balanced_accuracy"
    )

    print(f"\n{metric_name}")

    if on_mean > chance_level + 0.05 and np.all(
        on_values > chance_level
    ):
        print("STDP ON: above-chance performance across all seeds")
    else:
        print("STDP ON: reliable above-chance performance NOT established")

    if on_mean > off_mean:
        print("STDP comparison: ON has higher mean score")
    elif on_mean < off_mean:
        print("STDP comparison: OFF has higher mean score")
    else:
        print("STDP comparison: equal mean score")

    print(
        "Caution: three seeds are preliminary evidence, "
        "not a statistical proof."
    )


# Verify whether STDP actually changed weights.
stdp_changed = [
    r["training"]["plastic_synapses_changed"]
    for r in all_results["STDP_ON"]
]

off_changed = [
    r["training"]["plastic_synapses_changed"]
    for r in all_results["STDP_OFF"]
]

print("\nSYNAPTIC PLASTICITY CHECK")
print("STDP ON changed synapses:", stdp_changed)
print("STDP OFF changed synapses:", off_changed)

if all(x > 0 for x in stdp_changed):
    print("STDP weight-change mechanism: ACTIVE across all seeds")
else:
    print("STDP weight-change mechanism: NOT consistently active")

print("\n" + "=" * 72)
print("EXPERIMENT 003 COMPLETED")
print(f"Runtime: {time.time() - START_TIME:.2f} seconds")
print("=" * 72)

print("""
IMPORTANT LIMITATIONS:
1. The readout is an external linear decoder, not neural language generation.
2. Above-chance sequence classification does not prove reasoning.
3. Delayed performance tests retained neural information, not human-like memory.
4. The network does not autonomously create new neurons or connections.
5. No language understanding, broad generalization, or AGI is claimed.
""")
