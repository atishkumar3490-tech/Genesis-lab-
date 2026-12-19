
# ================================================================
# NEURAL INTELLIGENCE ENGINE (NIE)
# EXPERIMENT 004R
# NEURAL CORE ACTIVATION + CONTROLLED MEMORY VALIDATION
# ================================================================
#
# Tests:
# 1. LIF recurrent neural activity
# 2. Excitatory / inhibitory population activation
# 3. Per-neuron homeostasis calibration
# 4. Threshold saturation detection
# 5. STDP ON vs OFF paired comparison
# 6. AAB vs BAB sequence discrimination
# 7. Immediate, delayed and held-out timing tests
# 8. Classifier diagnostics and automatic validation gates
#
# Important:
# - The decoder is an external measurement instrument.
# - It does NOT control the neural network.
# - Sequence labels are never given to the neural core.
# - No result is assumed to pass in advance.
# ================================================================

import numpy as np
import time
import copy

np.set_printoptions(precision=4, suppress=True)

START_TIME = time.time()

# -------------------- CONFIGURATION -------------------------------

SEEDS = [11, 22, 33]

N_E = 64
N_I = 16
N = N_E + N_I

DT = 1.0
TAU_M = 10.0
TAU_SYN = 5.0
TAU_TRACE = 20.0
TAU_RATE = 100.0

THETA_MIN = 0.65
THETA_MAX = 1.60
THETA_INITIAL = 1.0

TARGET_RATE = 0.025
HOMEOSTASIS_RATE = 0.025

STDP_RATE = 0.002
STDP_W_MIN = 0.0
STDP_W_MAX = 0.60

CALIBRATION_STEPS = 1600
UNSUPERVISED_TRIALS = 300

SYMBOL_STEPS = 8
BLANK_BETWEEN_SYMBOLS = 5
PROBE_STEPS = 12

TRAIN_SAMPLES = 240
TEST_SAMPLES = 160

DELAYS = [0, 30, 60]
HELD_OUT_DURATIONS = [6, 10]

# A and B use different input channels.
A_PATTERN = np.array([1,0,1,0,1,0,1,0], dtype=float)
B_PATTERN = np.array([0,1,0,1,0,1,0,1], dtype=float)

# AAB = class 0; BAB = class 1.
SEQUENCES = [
    ([A_PATTERN, A_PATTERN, B_PATTERN], 0),
    ([B_PATTERN, A_PATTERN, B_PATTERN], 1)
]

# -------------------- NETWORK --------------------------------------

class NeuralCore:

    def __init__(self, seed, stdp_enabled):

        self.rng = np.random.default_rng(seed)
        self.stdp_enabled = stdp_enabled

        self.n = N
        self.n_e = N_E
        self.n_i = N_I

        self.theta = np.full(self.n, THETA_INITIAL)

        self.v = np.zeros(self.n)
        self.syn_current = np.zeros(self.n)
        self.refractory = np.zeros(self.n)

        self.pre_trace = np.zeros(self.n)
        self.post_trace = np.zeros(self.n)
        self.rate_trace = np.zeros(self.n)

        self.spikes = np.zeros(self.n)

        self.is_excitatory = np.zeros(self.n, dtype=bool)
        self.is_excitatory[:self.n_e] = True

        # Fixed input projections.
        # Direct input reaches both E and I populations.
        self.W_in = self.rng.uniform(0.75, 1.15, (self.n, 8))
        input_mask = self.rng.random((self.n, 8)) < 0.48
        self.W_in *= input_mask

        # Recurrent connectivity: W[target, source].
        self.W = np.zeros((self.n, self.n))
        self.plastic_mask = np.zeros((self.n, self.n), dtype=bool)

        connection_probability = 0.18

        for source in range(self.n):
            for target in range(self.n):

                if source == target:
                    continue

                if self.rng.random() > connection_probability:
                    continue

                source_exc = source < self.n_e
                target_exc = target < self.n_e

                if source_exc and target_exc:
                    weight = self.rng.uniform(0.035, 0.11)
                    self.plastic_mask[target, source] = True

                elif source_exc and not target_exc:
                    weight = self.rng.uniform(0.10, 0.19)

                elif not source_exc and target_exc:
                    weight = -self.rng.uniform(0.12, 0.24)

                else:
                    weight = -self.rng.uniform(0.04, 0.12)

                self.W[target, source] = weight

        self.initial_plastic_weights = self.W[self.plastic_mask].copy()

        self.total_stdp_events = 0

    def reset_trial_state(self):

        self.v.fill(0)
        self.syn_current.fill(0)
        self.refractory.fill(0)

        self.pre_trace.fill(0)
        self.post_trace.fill(0)
        self.rate_trace.fill(0)

        self.spikes.fill(0)

    def step(self, input_vector=None,
             plasticity=False, homeostasis=False):

        if input_vector is None:
            input_vector = np.zeros(8)

        # Decay recurrent synaptic current.
        self.syn_current *= np.exp(-DT / TAU_SYN)

        # Input current.
        external_current = self.W_in @ input_vector

        # Recurrent input from previous spikes.
        recurrent_current = self.W @ self.spikes

        total_current = external_current + self.syn_current

        # LIF membrane dynamics.
        active = self.refractory <= 0

        self.v[active] += (
            DT / TAU_M
        ) * (
            -self.v[active] + total_current[active]
        )

        self.refractory = np.maximum(
            0, self.refractory - DT
        )

        new_spikes = (
            (self.v >= self.theta) &
            active
        ).astype(float)

        self.v[new_spikes > 0] = 0.0
        self.refractory[new_spikes > 0] = 2.0

        # Store new spikes.
        self.spikes = new_spikes

        # Recurrent currents are applied to the next time step.
        self.syn_current += recurrent_current

        # Homeostasis: high activity raises threshold;
        # low activity lowers threshold.
        self.rate_trace += (
            new_spikes - self.rate_trace
        ) * (DT / TAU_RATE)

        if homeostasis:
            self.theta += (
                HOMEOSTASIS_RATE *
                (self.rate_trace - TARGET_RATE)
            )

            self.theta = np.clip(
                self.theta, THETA_MIN, THETA_MAX
            )

        # Pair-based STDP.
        if plasticity and self.stdp_enabled:

            decay = np.exp(-DT / TAU_TRACE)

            self.pre_trace *= decay
            self.post_trace *= decay

            potentiation = np.outer(
                new_spikes, self.pre_trace
            )

            depression = np.outer(
                self.post_trace, new_spikes
            )

            delta = STDP_RATE * (
                potentiation - depression
            )

            delta *= self.plastic_mask

            self.W += delta

            self.W[self.plastic_mask] = np.clip(
                self.W[self.plastic_mask],
                STDP_W_MIN,
                STDP_W_MAX
            )

            self.total_stdp_events += int(
                np.count_nonzero(delta)
            )

            self.pre_trace += new_spikes
            self.post_trace += new_spikes

        return new_spikes

    def run_steps(self, count, input_vector=None,
                  plasticity=False, homeostasis=False):

        history = []

        for _ in range(count):
            spikes = self.step(
                input_vector=input_vector,
                plasticity=plasticity,
                homeostasis=homeostasis
            )
            history.append(spikes.copy())

        if not history:
            return np.zeros((0, self.n))

        return np.asarray(history)

    def calibrate(self):

        rates = []

        for t in range(CALIBRATION_STEPS):

            # Alternating input patterns, with some mixed patterns.
            phase = (t // 20) % 4

            if phase == 0:
                x = A_PATTERN
            elif phase == 1:
                x = B_PATTERN
            elif phase == 2:
                x = np.ones(8)
            else:
                x = np.zeros(8)

            s = self.step(
                input_vector=x,
                plasticity=False,
                homeostasis=True
            )

            rates.append(s)

        rates = np.asarray(rates)

        self.calibration_rates = rates.mean(axis=0)

        return {
            "overall_rate": float(rates.mean()),
            "exc_rate": float(rates[:, :N_E].mean()),
            "inh_rate": float(rates[:, N_E:].mean()),
            "silent_fraction": float(
                np.mean(rates.mean(axis=0) == 0)
            ),
            "threshold_min": float(self.theta.min()),
            "threshold_max": float(self.theta.max()),
            "threshold_mean": float(self.theta.mean()),
            "lower_saturation": float(
                np.mean(self.theta <= THETA_MIN + 1e-8)
            ),
            "upper_saturation": float(
                np.mean(self.theta >= THETA_MAX - 1e-8)
            )
        }

    def present_sequence(self, sequence, duration=SYMBOL_STEPS,
                         plasticity=False):

        for symbol_index, symbol in enumerate(sequence):

            self.run_steps(
                duration,
                input_vector=symbol,
                plasticity=plasticity,
                homeostasis=False
            )

            if symbol_index < len(sequence) - 1:
                self.run_steps(
                    BLANK_BETWEEN_SYMBOLS,
                    plasticity=plasticity,
                    homeostasis=False
                )

    def extract_feature(self, sequence, delay=0,
                        duration=SYMBOL_STEPS,
                        plasticity=False):

        # Every trial starts with clean fast state.
        self.reset_trial_state()

        self.present_sequence(
            sequence,
            duration=duration,
            plasticity=plasticity
        )

        if delay > 0:
            self.run_steps(
                delay,
                input_vector=None,
                plasticity=plasticity,
                homeostasis=False
            )

        probe = self.run_steps(
            PROBE_STEPS,
            input_vector=None,
            plasticity=plasticity,
            homeostasis=False
        )

        # Mean population activity during blank probe.
        return probe.mean(axis=0)


# -------------------- DATA AND DECODER -----------------------------

def balanced_sequences(rng, count, duration=SYMBOL_STEPS):

    sequences = []
    labels = []

    for i in range(count // 2):
        sequences.append(SEQUENCES[0][0])
        labels.append(0)

        sequences.append(SEQUENCES[1][0])
        labels.append(1)

    order = rng.permutation(len(labels))

    return (
        [sequences[i] for i in order],
        np.asarray(labels)[order]
    )


def ridge_train(X, y, alpha=1.0):

    mean = X.mean(axis=0)
    std = X.std(axis=0)

    std[std < 1e-8] = 1.0

    Xn = (X - mean) / std

    # Add intercept.
    Xn = np.column_stack([
        np.ones(len(Xn)), Xn
    ])

    targets = y.astype(float)

    regularizer = alpha * np.eye(Xn.shape[1])
    regularizer[0, 0] = 0.0

    weights = np.linalg.solve(
        Xn.T @ Xn + regularizer,
        Xn.T @ targets
    )

    return mean, std, weights


def ridge_predict(X, model):

    mean, std, weights = model

    Xn = (X - mean) / std
    Xn = np.column_stack([
        np.ones(len(Xn)), Xn
    ])

    scores = Xn @ weights
    predictions = (scores >= 0.5).astype(int)

    return predictions, scores


def calculate_metrics(y_true, y_pred):

    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))

    recall_0 = tn / max(1, tn + fp)
    recall_1 = tp / max(1, tp + fn)

    balanced_accuracy = (
        recall_0 + recall_1
    ) / 2

    accuracy = np.mean(y_true == y_pred)

    return {
        "accuracy": float(accuracy),
        "balanced_accuracy": float(balanced_accuracy),
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
        "predicted_class_0": int(np.sum(y_pred == 0)),
        "predicted_class_1": int(np.sum(y_pred == 1))
    }


def feature_diagnostics(X, y):

    f0 = X[y == 0]
    f1 = X[y == 1]

    return {
        "class_0_feature_mean": float(f0.mean()),
        "class_1_feature_mean": float(f1.mean()),
        "class_0_feature_std": float(f0.std()),
        "class_1_feature_std": float(f1.std()),
        "overall_feature_std": float(X.std()),
        "feature_matrix_norm": float(np.linalg.norm(X))
    }


def collect_features(network, sequences, labels,
                     delay=0, duration=SYMBOL_STEPS):

    X = []

    for sequence in sequences:

        feature = network.extract_feature(
            sequence,
            delay=delay,
            duration=duration,
            plasticity=False
        )

        X.append(feature)

    return np.asarray(X), np.asarray(labels)


# -------------------- EXPERIMENT RUNNER ----------------------------

def run_condition(seed, stdp_enabled):

    mode = "STDP_ON" if stdp_enabled else "STDP_OFF"

    print("\n" + "=" * 68)
    print("SEED:", seed, "| MODE:", mode)
    print("=" * 68)

    net = NeuralCore(seed, stdp_enabled)

    # Phase 1: calibration.
    calibration = net.calibrate()

    print("\nPHASE 1 — CALIBRATION")
    for key, value in calibration.items():
        print(f"{key:24s}: {value:.5f}")

    # Calibration gates.
    activity_gate = (
        calibration["exc_rate"] > 0 and
        calibration["inh_rate"] > 0
    )

    saturation_gate = (
        calibration["lower_saturation"] < 0.50 and
        calibration["upper_saturation"] < 0.50
    )

    # Save calibrated thresholds.
    calibrated_theta = net.theta.copy()

    # Phase 2: unsupervised sequence exposure.
    print("\nPHASE 2 — UNSUPERVISED EXPOSURE")

    exposure_rng = np.random.default_rng(seed + 1000)

    for trial in range(UNSUPERVISED_TRIALS):

        sequence, _ = SEQUENCES[
            exposure_rng.integers(0, 2)
        ]

        net.reset_trial_state()

        net.present_sequence(
            sequence,
            duration=SYMBOL_STEPS,
            plasticity=True
        )

    # Verify thresholds were frozen during exposure.
    threshold_drift = float(
        np.max(np.abs(net.theta - calibrated_theta))
    )

    changed = np.abs(
        net.W[net.plastic_mask] -
        net.initial_plastic_weights
    )

    changed_synapses = int(
        np.count_nonzero(changed > 1e-8)
    )

    plastic_weight_change = float(
        np.mean(changed)
    ) if len(changed) else 0.0

    print("STDP events:", net.total_stdp_events)
    print("Changed plastic synapses:", changed_synapses)
    print("Mean absolute weight change:", plastic_weight_change)
    print("Threshold drift after calibration:", threshold_drift)

    # Phase 3: separate readout data.
    # Labels are only used by the external diagnostic decoder.
    print("\nPHASE 3 — READOUT CALIBRATION")

    data_rng = np.random.default_rng(seed + 2000)

    train_sequences, train_labels = balanced_sequences(
        data_rng, TRAIN_SAMPLES, SYMBOL_STEPS
    )

    X_train, y_train = collect_features(
        net,
        train_sequences,
        train_labels,
        delay=0,
        duration=SYMBOL_STEPS
    )

    model = ridge_train(X_train, y_train)

    # Independent immediate test.
    test_sequences, test_labels = balanced_sequences(
        np.random.default_rng(seed + 3000),
        TEST_SAMPLES,
        SYMBOL_STEPS
    )

    X_test, y_test = collect_features(
        net,
        test_sequences,
        test_labels,
        delay=0,
        duration=SYMBOL_STEPS
    )

    pred, scores = ridge_predict(X_test, model)
    immediate_metrics = calculate_metrics(y_test, pred)

    print("\nPHASE 4 — IMMEDIATE TEST")
    print(immediate_metrics)
    print("Score mean:", float(scores.mean()))
    print("Score std:", float(scores.std()))
    print("Feature diagnostics:", feature_diagnostics(X_test, y_test))

    # Delayed recall tests using the same trained readout.
    delay_results = {}

    for delay in [30, 60]:

        delay_sequences, delay_labels = balanced_sequences(
            np.random.default_rng(seed + 4000 + delay),
            TEST_SAMPLES,
            SYMBOL_STEPS
        )

        X_delay, y_delay = collect_features(
            net,
            delay_sequences,
            delay_labels,
            delay=delay,
            duration=SYMBOL_STEPS
        )

        delay_pred, delay_scores = ridge_predict(
            X_delay, model
        )

        metrics = calculate_metrics(
            y_delay, delay_pred
        )

        delay_results[delay] = metrics

        print(f"\nDELAYED RECALL — {delay} STEPS")
        print(metrics)
        print("Score std:", float(delay_scores.std()))
        print("Feature diagnostics:",
              feature_diagnostics(X_delay, y_delay))

    # Held-out symbol duration tests.
    heldout_results = {}

    for duration in HELD_OUT_DURATIONS:

        held_sequences, held_labels = balanced_sequences(
            np.random.default_rng(seed + 5000 + duration),
            TEST_SAMPLES,
            duration
        )

        X_held, y_held = collect_features(
            net,
            held_sequences,
            held_labels,
            delay=0,
            duration=duration
        )

        held_pred, held_scores = ridge_predict(
            X_held, model
        )

        metrics = calculate_metrics(
            y_held, held_pred
        )

        heldout_results[duration] = metrics

        print(f"\nHELD-OUT TIMING — {duration} STEPS")
        print(metrics)

    # Final-symbol-only control:
    # Both sequences have the same final symbol B.
    # This control checks whether the decoder can classify using
    # only the final symbol response.
    print("\nPHASE 5 — FINAL SYMBOL CONTROL")

    control_sequences = [
        [B_PATTERN] * 1
        for _ in range(TEST_SAMPLES)
    ]

    control_labels = np.array(
        [0, 1] * (TEST_SAMPLES // 2)
    )

    X_control, _ = collect_features(
        net,
        control_sequences,
        control_labels,
        delay=0,
        duration=SYMBOL_STEPS
    )

    control_pred, control_scores = ridge_predict(
        X_control, model
    )

    control_metrics = calculate_metrics(
        control_labels, control_pred
    )

    print("Final-symbol-only control:", control_metrics)

    # Shuffled-label sanity control.
    shuffled_labels = np.random.default_rng(
        seed + 6000
    ).permutation(y_train)

    shuffled_model = ridge_train(
        X_train, shuffled_labels
    )

    shuffled_pred, _ = ridge_predict(
        X_test, shuffled_model
    )

    shuffled_metrics = calculate_metrics(
        y_test, shuffled_pred
    )

    print("\nSHUFFLED-LABEL CONTROL")
    print(shuffled_metrics)

    # Per-condition gates.
    memory_gate = (
        immediate_metrics["balanced_accuracy"] > 0.50
    )

    delay_gate = (
        delay_results[30]["balanced_accuracy"] > 0.50 and
        delay_results[60]["balanced_accuracy"] > 0.50
    )

    result = {
        "seed": seed,
        "mode": mode,
        "calibration": calibration,
        "activity_gate": activity_gate,
        "saturation_gate": saturation_gate,
        "threshold_drift": threshold_drift,
        "changed_synapses": changed_synapses,
        "stdp_events": net.total_stdp_events,
        "immediate": immediate_metrics,
        "delays": delay_results,
        "heldout": heldout_results,
        "final_symbol_control": control_metrics,
        "shuffled_control": shuffled_metrics,
        "memory_gate": memory_gate,
        "delay_gate": delay_gate
    }

    return result


# -------------------- MAIN EXECUTION -------------------------------

print("=" * 68)
print("NIE — EXPERIMENT 004R")
print("NEURAL CORE ACTIVATION & MEMORY FOUNDATION CORRECTION")
print("=" * 68)

print("Neurons:", N)
print("Excitatory:", N_E)
print("Inhibitory:", N_I)
print("Seeds:", SEEDS)
print("STDP modes: ON / OFF")
print("Training trials:", UNSUPERVISED_TRIALS)
print("Readout training samples:", TRAIN_SAMPLES)
print("Independent test samples:", TEST_SAMPLES)

all_results = []

for seed in SEEDS:

    # Same seed means same initial network construction for
    # the STDP OFF and ON comparison.
    off_result = run_condition(seed, False)
    on_result = run_condition(seed, True)

    all_results.append(off_result)
    all_results.append(on_result)


# -------------------- AGGREGATE REPORT ------------------------------

print("\n" + "=" * 68)
print("FINAL AGGREGATE REPORT")
print("=" * 68)

for mode in ["STDP_OFF", "STDP_ON"]:

    rows = [
        r for r in all_results
        if r["mode"] == mode
    ]

    print("\nMODE:", mode)

    for metric in ["overall_rate", "exc_rate", "inh_rate"]:
        values = [
            r["calibration"][metric]
            for r in rows
        ]

        print(
            metric,
            "mean =", round(float(np.mean(values)), 5),
            "std =", round(float(np.std(values)), 5)
        )

    for name in ["immediate"]:
        values = [
            r[name]["balanced_accuracy"]
            for r in rows
        ]

        print(
            name,
            "balanced accuracy:",
            round(float(np.mean(values)), 4),
            "+/-",
            round(float(np.std(values)), 4)
        )

    for delay in [30, 60]:

        values = [
            r["delays"][delay]["balanced_accuracy"]
            for r in rows
        ]

        print(
            "delay", delay,
            "balanced accuracy:",
            round(float(np.mean(values)), 4),
            "+/-",
            round(float(np.std(values)), 4)
        )

    print(
        "Mean changed synapses:",
        round(float(np.mean([
            r["changed_synapses"] for r in rows
        ])), 2)
    )

    print(
        "Mean STDP events:",
        round(float(np.mean([
            r["stdp_events"] for r in rows
        ])), 2)
    )


# -------------------- VALIDATION GATES ------------------------------

print("\n" + "=" * 68)
print("AUTOMATIC VALIDATION GATES")
print("=" * 68)

for result in all_results:

    print(
        result["seed"],
        result["mode"],
        "| E/I activity:",
        "PASS" if result["activity_gate"] else "FAIL",
        "| Threshold stability:",
        "PASS" if result["saturation_gate"] else "FAIL",
        "| Immediate discrimination:",
        "PASS" if result["memory_gate"] else "FAIL",
        "| Delayed discrimination:",
        "PASS" if result["delay_gate"] else "FAIL"
    )


# STDP effect is measured by paired seed differences.
off_rows = {
    r["seed"]: r for r in all_results
    if r["mode"] == "STDP_OFF"
}

on_rows = {
    r["seed"]: r for r in all_results
    if r["mode"] == "STDP_ON"
}

paired_differences = []

for seed in SEEDS:

    difference = (
        on_rows[seed]["immediate"]["balanced_accuracy"] -
        off_rows[seed]["immediate"]["balanced_accuracy"]
    )

    paired_differences.append(difference)

print("\nPAIRED STDP EFFECT — IMMEDIATE")
print("Per-seed differences:", paired_differences)
print("Mean difference:", float(np.mean(paired_differences)))


# Overall validation.
all_activity_pass = all(
    r["activity_gate"] for r in all_results
)

all_threshold_pass = all(
    r["saturation_gate"] for r in all_results
)

any_memory_signal = any(
    r["memory_gate"] for r in all_results
)

all_delayed_fail = all(
    not r["delay_gate"] for r in all_results
)

stdp_changed = all(
    on_rows[s]["changed_synapses"] > 0
    for s in SEEDS
)

stdp_off_unchanged = all(
    off_rows[s]["changed_synapses"] == 0
    for s in SEEDS
)

print("\n" + "=" * 68)
print("EXPERIMENT 004R FINAL STATUS")
print("=" * 68)

print("E/I activity validated:", all_activity_pass)
print("Homeostasis thresholds stable:", all_threshold_pass)
print("STDP changes weights:", stdp_changed)
print("STDP OFF remains unchanged:", stdp_off_unchanged)
print("Any immediate memory signal:", any_memory_signal)
print("All delayed tests fail:", all_delayed_fail)

if not all_activity_pass:
    print("\nRESULT: CORE ACTIVATION FAILURE")
    print("Do not interpret memory scores until E/I activity is corrected.")

elif not all_threshold_pass:
    print("\nRESULT: HOMEOSTASIS CALIBRATION FAILURE")
    print("Threshold saturation remains. Do not claim a memory pass.")

elif not stdp_off_unchanged:
    print("\nRESULT: CONTROL FAILURE")
    print("STDP OFF condition changed weights unexpectedly.")

elif not stdp_changed:
    print("\nRESULT: STDP VALIDATION FAILURE")
    print("STDP ON did not produce measurable synaptic changes.")

elif any_memory_signal and not all_delayed_fail:
    print("\nRESULT: PRELIMINARY MEMORY SIGNAL")
    print("Requires repeated seeds and independent confirmation.")

else:
    print("\nRESULT: MEMORY NOT DEMONSTRATED")
    print("Neural activity and plasticity must be distinguished")
    print("from successful sequence learning and delayed recall.")

print("\nRuntime:", round(time.time() - START_TIME, 2), "seconds")
print("=" * 68)
