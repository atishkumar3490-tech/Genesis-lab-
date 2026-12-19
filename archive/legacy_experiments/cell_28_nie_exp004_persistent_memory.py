
# =====================================================================
# NEURAL INTELLIGENCE ENGINE (NIE)
# EXPERIMENT 004 — PERSISTENT MEMORY & GENERALIZATION
# Complete single-cell Google Colab implementation
#
# Main corrections:
# 1. previous_spikes reset at every trial.
# 2. Matched-final-symbol sequences: AAB vs BAB.
# 3. No input during recall/probe windows.
# 4. Paired STDP ON/OFF networks with identical initialization.
# 5. Homeostasis ON during training, frozen during evaluation.
# 6. Immediate, timing-generalization and delayed recall tests.
# 7. Separate readout training and test data.
# 8. Shuffled-label control.
# 9. Multiple seeds and network-health reporting.
#
# No LLM, Transformer, pretrained model or external AI.
# =====================================================================

import numpy as np
import time

START_TIME = time.time()

# ---------------------- CONFIGURATION -------------------------------

SEEDS = [11, 22, 33]

N_E = 48
N_I = 16
N = N_E + N_I

TRAIN_TRIALS = 300
READOUT_TRIALS = 100
TEST_TRIALS = 120

PULSE_DURATION = 8
SYMBOL_GAP = 7

PROBE_WINDOW = 12

DELAYS = [0, 30, 60]

DT = 1.0
TAU_MEM = 20.0
TAU_CURRENT = 5.0
TAU_TRACE = 20.0

INPUT_AMPLITUDE = 2.0

BASE_THRESHOLD = 1.0
THRESHOLD_MIN = 0.65
THRESHOLD_MAX = 1.65

HOMEOSTASIS_TARGET = 0.075
HOMEOSTASIS_RATE = 0.0008

STDP_RATE = 0.0015
WEIGHT_MIN = 0.0
WEIGHT_MAX = 0.45

# Both sequences finish with A followed by B.
# Class 0 = AAB
# Class 1 = BAB
SEQUENCES = {
    0: (0, 0, 1),
    1: (1, 0, 1)
}

# ---------------------- NEURAL NETWORK ------------------------------

class NeuralCore:

    def __init__(self, seed, stdp_enabled):

        self.seed = seed
        self.rng = np.random.default_rng(seed)

        self.stdp_enabled = stdp_enabled
        self.homeostasis_enabled = True

        self.W = np.zeros((N, N), dtype=np.float64)

        # Recurrent connectivity.
        probability = 0.18

        for target in range(N):
            for source in range(N):

                if target == source:
                    continue

                if self.rng.random() > probability:
                    continue

                if source < N_E:
                    self.W[target, source] = self.rng.uniform(
                        0.04, 0.18
                    )
                else:
                    self.W[target, source] = -self.rng.uniform(
                        0.08, 0.25
                    )

        # E -> E plastic synapses only.
        self.plastic_mask = np.zeros((N, N), dtype=bool)

        self.plastic_mask[:N_E, :N_E] = (
            self.W[:N_E, :N_E] > 0
        )

        # Two input channels.
        self.input_projection = np.zeros((N, 2))

        for symbol in range(2):

            selected_e = self.rng.choice(
                N_E, size=12, replace=False
            )

            self.input_projection[selected_e, symbol] = (
                self.rng.uniform(0.7, 1.2, len(selected_e))
            )

            selected_i = self.rng.choice(
                np.arange(N_E, N),
                size=3,
                replace=False
            )

            self.input_projection[selected_i, symbol] = (
                self.rng.uniform(0.25, 0.55, len(selected_i))
            )

        self.threshold = np.full(N, BASE_THRESHOLD)

        self.rate_trace = np.zeros(N)

        self.stdp_events = 0
        self.potentiation_total = 0.0
        self.depression_total = 0.0

        self.total_spikes = 0
        self.e_spikes = 0
        self.i_spikes = 0
        self.total_steps = 0

        self.initial_weights = self.W.copy()

        self.reset_trial_state()

    def reset_trial_state(self):

        self.v = np.zeros(N)
        self.current = np.zeros(N)

        # CRITICAL FIX:
        # Previous trial spikes must never leak into a new trial.
        self.previous_spikes = np.zeros(N)

        self.refractory = np.zeros(N, dtype=np.int32)

        self.pre_trace = np.zeros(N)
        self.post_trace = np.zeros(N)

    def set_learning(self, stdp=None, homeostasis=None):

        if stdp is not None:
            self.stdp_enabled = stdp

        if homeostasis is not None:
            self.homeostasis_enabled = homeostasis

    def step(self, external_input):

        self.current *= np.exp(-DT / TAU_CURRENT)

        recurrent = self.W @ self.previous_spikes

        self.current += recurrent

        active = self.refractory <= 0

        self.refractory[~active] -= 1
        self.v[~active] = 0.0

        total_input = self.current + external_input

        dv = (
            -self.v + total_input
        ) * (DT / TAU_MEM)

        self.v[active] += dv[active]

        spikes = (
            (self.v >= self.threshold) & active
        ).astype(float)

        self.v[spikes > 0] = 0.0
        self.refractory[spikes > 0] = 2

        self.previous_spikes = spikes.copy()

        # Activity statistics.
        self.total_spikes += int(spikes.sum())
        self.e_spikes += int(spikes[:N_E].sum())
        self.i_spikes += int(spikes[N_E:].sum())
        self.total_steps += 1

        # Homeostatic rate tracking.
        decay = np.exp(-DT / 100.0)

        self.rate_trace = (
            decay * self.rate_trace +
            (1.0 - decay) * spikes
        )

        if self.homeostasis_enabled:

            self.threshold += HOMEOSTASIS_RATE * (
                self.rate_trace - HOMEOSTASIS_TARGET
            )

            self.threshold = np.clip(
                self.threshold,
                THRESHOLD_MIN,
                THRESHOLD_MAX
            )

        # Pair-based STDP.
        self.pre_trace *= np.exp(-DT / TAU_TRACE)
        self.post_trace *= np.exp(-DT / TAU_TRACE)

        if self.stdp_enabled:

            potentiation = np.outer(
                spikes, self.pre_trace
            )

            depression = np.outer(
                self.post_trace, spikes
            )

            delta = STDP_RATE * (
                potentiation - depression
            )

            delta *= self.plastic_mask

            self.potentiation_total += float(
                np.maximum(delta, 0).sum()
            )

            self.depression_total += float(
                np.maximum(-delta, 0).sum()
            )

            self.stdp_events += int(
                np.count_nonzero(delta)
            )

            self.W += delta

            self.W[:N_E, :N_E] = np.clip(
                self.W[:N_E, :N_E],
                WEIGHT_MIN,
                WEIGHT_MAX
            )

        self.pre_trace += spikes
        self.post_trace += spikes

        return spikes

    def run_sequence(
        self,
        sequence,
        pulse_duration=PULSE_DURATION,
        gap=SYMBOL_GAP,
        delay=0
    ):

        self.reset_trial_state()

        # Three symbol presentations.
        for index, symbol in enumerate(sequence):

            external = (
                INPUT_AMPLITUDE *
                self.input_projection[:, symbol]
            )

            for _ in range(pulse_duration):
                self.step(external)

            # No input between symbols.
            if index < len(sequence) - 1:

                for _ in range(gap):
                    self.step(np.zeros(N))

        # Blank delay: no input is allowed.
        for _ in range(delay):
            self.step(np.zeros(N))

        # Blank probe: measure spontaneous/recurrent response.
        probe = []

        for _ in range(PROBE_WINDOW):
            spikes = self.step(np.zeros(N))
            probe.append(spikes)

        return np.asarray(probe).mean(axis=0)

    def statistics(self):

        mask = self.plastic_mask

        initial = self.initial_weights[mask]
        final = self.W[mask]

        changed = int(
            np.count_nonzero(
                np.abs(final - initial) > 1e-9
            )
        )

        return {
            "firing_rate": (
                self.total_spikes /
                max(1, N * self.total_steps)
            ),
            "E_spikes": self.e_spikes,
            "I_spikes": self.i_spikes,
            "total_spikes": self.total_spikes,
            "stdp_events": self.stdp_events,
            "potentiation": self.potentiation_total,
            "depression": self.depression_total,
            "changed_synapses": changed,
            "eligible_synapses": int(mask.sum()),
            "mean_weight": float(final.mean()) if len(final) else 0,
            "mean_threshold": float(self.threshold.mean()),
            "silent_fraction": float(
                np.mean(self.rate_trace < 0.001)
            )
        }


# ---------------------- TRAINING DATA -------------------------------

def balanced_labels(rng, count_per_class):

    labels = np.array(
        [0] * count_per_class +
        [1] * count_per_class
    )

    rng.shuffle(labels)

    return labels


def train_core(core, seed):

    rng = np.random.default_rng(seed + 1000)

    labels = balanced_labels(
        rng,
        TRAIN_TRIALS // 2
    )

    for label in labels:

        core.run_sequence(
            SEQUENCES[int(label)]
        )

    # Freeze both learning mechanisms during evaluation.
    core.set_learning(
        stdp=False,
        homeostasis=False
    )

    return core.statistics()


# ---------------------- READOUT DATA --------------------------------

def collect_data(
    core,
    seed,
    count_per_class,
    pulse_duration,
    gap,
    delay
):

    rng = np.random.default_rng(seed)

    labels = balanced_labels(
        rng,
        count_per_class
    )

    X = []
    y = []

    for label in labels:

        features = core.run_sequence(
            SEQUENCES[int(label)],
            pulse_duration=pulse_duration,
            gap=gap,
            delay=delay
        )

        X.append(features)
        y.append(label)

    return np.asarray(X), np.asarray(y)


# ---------------------- LINEAR READOUT ------------------------------

def fit_readout(X, y):

    mean = X.mean(axis=0)
    std = X.std(axis=0) + 1e-6

    Xn = (X - mean) / std

    Xaug = np.column_stack([
        Xn,
        np.ones(len(Xn))
    ])

    targets = np.where(y == 0, -1.0, 1.0)

    ridge = 1.0

    regularizer = np.eye(Xaug.shape[1])
    regularizer[-1, -1] = 0.0

    weights = np.linalg.solve(
        Xaug.T @ Xaug + ridge * regularizer,
        Xaug.T @ targets
    )

    return {
        "mean": mean,
        "std": std,
        "weights": weights
    }


def predict(model, X):

    Xn = (
        X - model["mean"]
    ) / model["std"]

    Xaug = np.column_stack([
        Xn,
        np.ones(len(Xn))
    ])

    return (
        Xaug @ model["weights"] >= 0
    ).astype(int)


# ---------------------- METRICS -------------------------------------

def calculate_metrics(y, pred):

    tn = int(np.sum((y == 0) & (pred == 0)))
    fp = int(np.sum((y == 0) & (pred == 1)))
    fn = int(np.sum((y == 1) & (pred == 0)))
    tp = int(np.sum((y == 1) & (pred == 1)))

    accuracy = (tn + tp) / max(1, len(y))

    recall_a = tn / max(1, tn + fp)
    recall_b = tp / max(1, tp + fn)

    balanced = (recall_a + recall_b) / 2

    return {
        "accuracy": accuracy,
        "balanced": balanced,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp
    }


# ---------------------- ONE CONDITION -------------------------------

def run_condition(seed, stdp_enabled):

    core = NeuralCore(
        seed=seed,
        stdp_enabled=stdp_enabled
    )

    core.set_learning(
        stdp=stdp_enabled,
        homeostasis=True
    )

    training_stats = train_core(core, seed)

    # Immediate readout calibration.
    X_train, y_train = collect_data(
        core,
        seed + 20000,
        READOUT_TRIALS,
        PULSE_DURATION,
        SYMBOL_GAP,
        delay=0
    )

    model = fit_readout(X_train, y_train)

    # Independent immediate test.
    X_test, y_test = collect_data(
        core,
        seed + 30000,
        TEST_TRIALS,
        PULSE_DURATION,
        SYMBOL_GAP,
        delay=0
    )

    immediate = calculate_metrics(
        y_test,
        predict(model, X_test)
    )

    # Held-out timing:
    # Same trained readout, different pulse/gap timing.
    X_timing, y_timing = collect_data(
        core,
        seed + 40000,
        TEST_TRIALS,
        pulse_duration=6,
        gap=12,
        delay=0
    )

    timing = calculate_metrics(
        y_timing,
        predict(model, X_timing)
    )

    delayed_results = {}

    for delay in DELAYS:

        if delay == 0:
            continue

        # A new readout is calibrated at this delay.
        # This measures whether information remains decodable.
        X_delay_train, y_delay_train = collect_data(
            core,
            seed + 50000 + delay,
            READOUT_TRIALS,
            PULSE_DURATION,
            SYMBOL_GAP,
            delay=delay
        )

        delay_model = fit_readout(
            X_delay_train,
            y_delay_train
        )

        X_delay_test, y_delay_test = collect_data(
            core,
            seed + 60000 + delay,
            TEST_TRIALS,
            PULSE_DURATION,
            SYMBOL_GAP,
            delay=delay
        )

        delayed_results[delay] = calculate_metrics(
            y_delay_test,
            predict(delay_model, X_delay_test)
        )

        # Also test the original immediate readout at delay.
        transfer = calculate_metrics(
            y_delay_test,
            predict(model, X_delay_test)
        )

        delayed_results[delay]["immediate_readout_transfer"] = (
            transfer["balanced"]
        )

    # Shuffled-label control:
    # If the decoder is trained on random labels, it should not
    # reliably predict the actual sequence identity.
    shuffled_rng = np.random.default_rng(seed + 70000)

    shuffled_labels = y_train.copy()
    shuffled_rng.shuffle(shuffled_labels)

    shuffled_model = fit_readout(
        X_train,
        shuffled_labels
    )

    shuffled_control = calculate_metrics(
        y_test,
        predict(shuffled_model, X_test)
    )

    return {
        "training": training_stats,
        "immediate": immediate,
        "timing": timing,
        "delayed": delayed_results,
        "shuffled_control": shuffled_control
    }


# ---------------------- EXPERIMENT RUN ------------------------------

print("=" * 72)
print("NIE EXPERIMENT 004")
print("PERSISTENT MEMORY & GENERALIZATION")
print("=" * 72)

print("Sequences: AAB vs BAB")
print("Shared final symbols: AB")
print("Probe: blank input only")
print("STDP OFF vs STDP ON")
print("Homeostasis: ON during training, frozen during testing")
print("Seeds:", SEEDS)

results = {
    "STDP_OFF": [],
    "STDP_ON": []
}

for seed in SEEDS:

    print("\n" + "#" * 72)
    print("SEED:", seed)

    for enabled, name in [
        (False, "STDP_OFF"),
        (True, "STDP_ON")
    ]:

        print("\nCONDITION:", name)

        result = run_condition(seed, enabled)

        results[name].append(result)

        tr = result["training"]
        im = result["immediate"]
        ti = result["timing"]
        sc = result["shuffled_control"]

        print("\nTRAINING")
        print("STDP events:", tr["stdp_events"])
        print("Changed synapses:",
              tr["changed_synapses"], "/", tr["eligible_synapses"])
        print("Potentiation:", round(tr["potentiation"], 5))
        print("Depression:", round(tr["depression"], 5))
        print("Mean plastic weight:", round(tr["mean_weight"], 5))
        print("Mean threshold:", round(tr["mean_threshold"], 5))

        print("\nIMMEDIATE BLANK-PROBE TEST")
        print("Accuracy:", round(im["accuracy"], 4))
        print("Balanced accuracy:", round(im["balanced"], 4))
        print("Confusion TN FP FN TP:",
              im["TN"], im["FP"], im["FN"], im["TP"])

        print("\nHELD-OUT TIMING")
        print("Accuracy:", round(ti["accuracy"], 4))
        print("Balanced accuracy:", round(ti["balanced"], 4))

        print("\nDELAYED RECALL")

        for delay, metrics in result["delayed"].items():

            print(
                f"Delay {delay}: "
                f"balanced={metrics['balanced']:.4f}, "
                f"immediate-readout-transfer="
                f"{metrics['immediate_readout_transfer']:.4f}"
            )

        print("\nSHUFFLED-LABEL CONTROL")
        print("Balanced accuracy:",
              round(sc["balanced"], 4))

        print("\nNETWORK HEALTH")
        print("Firing rate:", round(tr["firing_rate"], 5))
        print("Silent fraction:", round(tr["silent_fraction"], 5))
        print("Excitatory spikes:", tr["E_spikes"])
        print("Inhibitory spikes:", tr["I_spikes"])


# ---------------------- AGGREGATE REPORT ----------------------------

def aggregate(condition, group, metric):

    values = np.array([
        r[group][metric]
        for r in results[condition]
    ], dtype=float)

    return (
        float(values.mean()),
        float(values.std()),
        values
    )


print("\n" + "=" * 72)
print("FINAL AGGREGATE REPORT")
print("=" * 72)

for group, title in [
    ("immediate", "IMMEDIATE BLANK-PROBE"),
    ("timing", "HELD-OUT TIMING")
]:

    print("\n", title)

    for condition in ["STDP_OFF", "STDP_ON"]:

        mean, std, values = aggregate(
            condition, group, "balanced"
        )

        print(
            f"{condition}: {mean:.4f} ± {std:.4f} "
            f"| seeds={np.round(values, 4)}"
        )

    off, _, _ = aggregate("STDP_OFF", group, "balanced")
    on, _, _ = aggregate("STDP_ON", group, "balanced")

    print("STDP effect:", round(on - off, 4))


print("\nDELAYED RECALL")

for delay in [30, 60]:

    print("\nDelay:", delay)

    for condition in ["STDP_OFF", "STDP_ON"]:

        values = np.array([
            r["delayed"][delay]["balanced"]
            for r in results[condition]
        ])

        transfer_values = np.array([
            r["delayed"][delay]["immediate_readout_transfer"]
            for r in results[condition]
        ])

        print(
            f"{condition}: "
            f"delay-trained-readout={values.mean():.4f} "
            f"± {values.std():.4f}"
        )

        print(
            f"  Immediate-readout transfer: "
            f"{transfer_values.mean():.4f}"
        )


print("\nSHUFFLED LABEL CONTROL")

for condition in ["STDP_OFF", "STDP_ON"]:

    values = np.array([
        r["shuffled_control"]["balanced"]
        for r in results[condition]
    ])

    print(
        condition,
        "mean balanced accuracy:",
        round(float(values.mean()), 4)
    )


# ---------------------- FINAL INTERPRETATION ------------------------

print("\n" + "=" * 72)
print("FINAL SCIENTIFIC VERDICT")
print("=" * 72)

chance = 0.50

for condition in ["STDP_OFF", "STDP_ON"]:

    immediate, _, immediate_values = aggregate(
        condition, "immediate", "balanced"
    )

    timing, _, timing_values = aggregate(
        condition, "timing", "balanced"
    )

    delayed30 = np.array([
        r["delayed"][30]["balanced"]
        for r in results[condition]
    ])

    delayed60 = np.array([
        r["delayed"][60]["balanced"]
        for r in results[condition]
    ])

    print("\n", condition)

    print("Immediate:",
          round(immediate, 4),
          "|", np.round(immediate_values, 4))

    print("Timing:",
          round(timing, 4),
          "|", np.round(timing_values, 4))

    print("Delay 30:",
          round(float(delayed30.mean()), 4),
          "|", np.round(delayed30, 4))

    print("Delay 60:",
          round(float(delayed60.mean()), 4),
          "|", np.round(delayed60, 4))

    if immediate > chance + 0.05 and np.all(
        immediate_values > chance
    ):
        print("Immediate sequence information: SUPPORTED")
    else:
        print("Immediate sequence information: NOT ESTABLISHED")

    if timing > chance + 0.05 and np.all(
        timing_values > chance
    ):
        print("Timing generalization: SUPPORTED")
    else:
        print("Timing generalization: NOT ESTABLISHED")

    if (
        delayed30.mean() > chance + 0.05
        and delayed60.mean() > chance + 0.05
    ):
        print("Delayed information: SUPPORTED at both tested delays")
    else:
        print("Delayed memory: NOT ESTABLISHED at both tested delays")


off, _, _ = aggregate(
    "STDP_OFF", "immediate", "balanced"
)

on, _, _ = aggregate(
    "STDP_ON", "immediate", "balanced"
)

print("\nSTDP IMMEDIATE PERFORMANCE EFFECT:", round(on - off, 4))

if on > off + 0.05:
    print("STDP: positive immediate performance difference")
elif on < off - 0.05:
    print("STDP: negative immediate performance difference")
else:
    print("STDP: no meaningful immediate performance difference")

changed = [
    r["training"]["changed_synapses"]
    for r in results["STDP_ON"]
]

print("STDP changed synapses across seeds:", changed)

if all(x > 0 for x in changed):
    print("STDP weight modification: CONFIRMED")
else:
    print("STDP weight modification: NOT CONSISTENT")

print("\n" + "=" * 72)
print("EXPERIMENT 004 COMPLETED")
print("Runtime:", round(time.time() - START_TIME, 2), "seconds")
print("=" * 72)

print("""
SCIENTIFIC LIMITATIONS:

1. The linear readout is external to the neural core.
2. The core receives symbols through fixed input projections.
3. AAB/BAB classification demonstrates sequence-related information,
   not language understanding or general reasoning.
4. Delay tests measure decodability after blank intervals.
5. STDP changes do not automatically imply useful learning.
6. Three seeds provide preliminary evidence, not statistical proof.
7. No autonomous neuron creation or structural plasticity is tested.
""")
