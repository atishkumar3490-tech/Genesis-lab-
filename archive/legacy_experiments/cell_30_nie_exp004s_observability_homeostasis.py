
import numpy as np

# ============================================================
# NIE EXPERIMENT 004S
# NEURAL STATE OBSERVABILITY + HOMEOSTASIS VALIDATION
# ============================================================

SEEDS = [11, 22, 33]

N_E, N_I = 64, 16
N = N_E + N_I
N_INPUT = 8

DT = 1.0
TAU_M = 20.0
TAU_SYN = 6.0
TAU_RATE = 100.0

THETA_INITIAL = 1.0
THETA_MIN, THETA_MAX = 0.65, 1.60

TARGET_RATE = 0.045
HOMEOSTASIS_ETA = 0.0010
CALIBRATION_STEPS = 1200

SYMBOL_STEPS = 12
TRAIN_TRIALS = 160
TEST_TRIALS_PER_CLASS = 60

DELAYS = [0, 10, 30, 60]

STDP_RATE = 0.002
STDP_TAU = 20.0

W_MIN, W_MAX = 0.0, 0.35

A = np.array([1,1,1,1,0,0,0,0], dtype=float)
B = np.array([0,0,0,0,1,1,1,1], dtype=float)

# Both sequences share their final two symbols: AB.
SEQUENCES = {
    0: [A, A, B],
    1: [B, A, B]
}


# ============================================================
# METRICS
# ============================================================

def balanced_accuracy(y_true, y_pred):
    recalls = []

    for cls in (0, 1):
        mask = y_true == cls

        if np.any(mask):
            recalls.append(
                float(np.mean(y_pred[mask] == cls))
            )
        else:
            recalls.append(0.0)

    return float(np.mean(recalls))


# ============================================================
# NETWORK INITIALIZATION
# ============================================================

def make_network(seed, stdp_enabled):

    rng = np.random.default_rng(seed)

    # W[target, source]
    W = np.zeros((N, N), dtype=float)

    for target in range(N):
        for source in range(N):

            if rng.random() < 0.16:

                if source < N_E and target < N_E:
                    W[target, source] = rng.uniform(0.035, 0.11)

                elif source < N_E and target >= N_E:
                    W[target, source] = rng.uniform(0.05, 0.13)

                elif source >= N_E and target < N_E:
                    W[target, source] = -rng.uniform(0.07, 0.15)

                else:
                    W[target, source] = -rng.uniform(0.03, 0.09)

    np.fill_diagonal(W, 0.0)

    W_in = rng.uniform(
        0.48, 0.78,
        size=(N, N_INPUT)
    )

    W_in *= (
        rng.random((N, N_INPUT)) < 0.78
    )

    return {
        "rng": rng,
        "W": W,
        "W_initial": W.copy(),
        "W_in": W_in,

        "v": np.zeros(N),
        "syn": np.zeros(N),
        "spikes": np.zeros(N),
        "refractory": np.zeros(N, dtype=int),

        "theta": np.full(N, THETA_INITIAL),
        "rate_trace": np.zeros(N),

        "pre_trace": np.zeros(N),
        "post_trace": np.zeros(N),

        "stdp_enabled": bool(stdp_enabled),
        "stdp_events": 0
    }


# ============================================================
# TRIAL RESET
# ============================================================

def reset_trial(net):

    net["v"].fill(0.0)
    net["syn"].fill(0.0)
    net["spikes"].fill(0.0)
    net["refractory"].fill(0)

    net["pre_trace"].fill(0.0)
    net["post_trace"].fill(0.0)


# ============================================================
# LIF + RECURRENT SYNAPTIC DYNAMICS
# ============================================================

def step(net, input_vector=None, plasticity=False):

    if input_vector is None:
        input_vector = np.zeros(N_INPUT)

    W = net["W"]

    old_spikes = net["spikes"].copy()

    # Decay and recurrent synaptic transmission.
    net["syn"] *= np.exp(-DT / TAU_SYN)
    net["syn"] += W @ old_spikes

    external = net["W_in"] @ input_vector
    total_current = external + net["syn"]

    active = net["refractory"] <= 0

    net["v"][active] += (
        DT / TAU_M
    ) * (
        -net["v"][active] + total_current[active]
    )

    net["refractory"] = np.maximum(
        net["refractory"] - 1, 0
    )

    new_spikes = (
        (net["v"] >= net["theta"]) & active
    ).astype(float)

    net["v"][new_spikes > 0] = 0.0
    net["refractory"][new_spikes > 0] = 2

    net["spikes"] = new_spikes

    # STDP: excitatory-to-excitatory synapses only.
    if plasticity and net["stdp_enabled"]:

        decay = np.exp(-DT / STDP_TAU)

        net["pre_trace"] *= decay
        net["post_trace"] *= decay

        potentiation = np.outer(
            new_spikes,
            net["pre_trace"]
        )

        depression = np.outer(
            net["post_trace"],
            new_spikes
        )

        delta = STDP_RATE * (
            potentiation - depression
        )

        ee_mask = np.zeros_like(W, dtype=bool)

        ee_mask[:N_E, :N_E] = (
            W[:N_E, :N_E] > 0
        )

        active_updates = (
            (np.abs(delta) > 1e-12) & ee_mask
        )

        net["stdp_events"] += int(
            np.count_nonzero(active_updates)
        )

        W[ee_mask] = np.clip(
            W[ee_mask] + delta[ee_mask],
            W_MIN,
            W_MAX
        )

        net["pre_trace"] += new_spikes
        net["post_trace"] += new_spikes

    return new_spikes


# ============================================================
# RUN SIMULATION STEPS
# ============================================================

def run_steps(
    net,
    input_vector,
    steps,
    plasticity=False,
    homeostasis=False
):

    spike_log = np.zeros((steps, N), dtype=float)

    for t in range(steps):

        s = step(
            net,
            input_vector,
            plasticity=plasticity
        )

        spike_log[t] = s

        if homeostasis:

            net["rate_trace"] += (
                s - net["rate_trace"]
            ) * (DT / TAU_RATE)

            net["theta"] += (
                HOMEOSTASIS_ETA *
                (net["rate_trace"] - TARGET_RATE)
            )

            net["theta"] = np.clip(
                net["theta"],
                THETA_MIN,
                THETA_MAX
            )

    return spike_log


# ============================================================
# HOMEOSTASIS CALIBRATION
# ============================================================

def calibrate_homeostasis(net):

    rates = []

    for t in range(CALIBRATION_STEPS):

        x = A if (t // 12) % 2 == 0 else B

        s = step(
            net,
            x,
            plasticity=False
        )

        net["rate_trace"] += (
            s - net["rate_trace"]
        ) * (DT / TAU_RATE)

        net["theta"] += (
            HOMEOSTASIS_ETA *
            (net["rate_trace"] - TARGET_RATE)
        )

        net["theta"] = np.clip(
            net["theta"],
            THETA_MIN,
            THETA_MAX
        )

        rates.append(s)

    rates = np.asarray(rates)

    return {
        "overall_rate": float(rates.mean()),

        "exc_rate": float(
            rates[:, :N_E].mean()
        ),

        "inh_rate": float(
            rates[:, N_E:].mean()
        ),

        "silent_fraction": float(
            np.mean(rates.sum(axis=0) == 0)
        ),

        "theta_min": float(net["theta"].min()),
        "theta_median": float(np.median(net["theta"])),
        "theta_mean": float(net["theta"].mean()),
        "theta_max": float(net["theta"].max()),

        "theta_lower_sat": float(
            np.mean(net["theta"] <= THETA_MIN + 1e-9)
        ),

        "theta_upper_sat": float(
            np.mean(net["theta"] >= THETA_MAX - 1e-9)
        )
    }


# ============================================================
# NEURAL STATE OBSERVATION
# ============================================================

def capture_state(net, recent_spikes):

    if len(recent_spikes):
        recent_rate = recent_spikes.mean(axis=0)
    else:
        recent_rate = np.zeros(N)

    return np.concatenate([
        recent_rate,
        net["v"].copy(),
        net["syn"].copy()
    ])


def run_sequence_and_capture(
    net,
    sequence,
    plasticity=False
):

    reset_trial(net)

    recent = []
    symbol_rates = []

    for symbol in sequence:

        log = run_steps(
            net,
            symbol,
            SYMBOL_STEPS,
            plasticity=plasticity
        )

        recent.extend(log.tolist())
        recent = recent[-8:]

        symbol_rates.append(float(log.mean()))

    features = {
        0: capture_state(
            net,
            np.asarray(recent)
        )
    }

    current_delay = 0

    # Blank periods: update spike history too.
    # This prevents old sequence spikes leaking into delayed features.
    for delay in DELAYS[1:]:

        blank_log = run_steps(
            net,
            np.zeros(N_INPUT),
            delay - current_delay,
            plasticity=False
        )

        recent.extend(blank_log.tolist())
        recent = recent[-8:]

        current_delay = delay

        features[delay] = capture_state(
            net,
            np.asarray(recent)
        )

    return features, symbol_rates


# ============================================================
# DATASET GENERATION
# ============================================================

def make_dataset(
    net,
    n_per_class,
    seed_offset=9000
):

    rng = np.random.default_rng(seed_offset)

    data = {
        d: [] for d in DELAYS
    }

    labels = []
    symbol_activity = []

    for cls in (0, 1):

        for _ in range(n_per_class):

            features, sym_rates = run_sequence_and_capture(
                net,
                SEQUENCES[cls],
                plasticity=False
            )

            for d in DELAYS:
                data[d].append(features[d])

            labels.append(cls)
            symbol_activity.append(sym_rates)

    order = rng.permutation(len(labels))

    y = np.asarray(labels, dtype=int)[order]

    for d in DELAYS:
        data[d] = np.asarray(data[d])[order]

    return (
        data,
        y,
        np.asarray(symbol_activity)
    )


# ============================================================
# READOUT: DIAGNOSTIC ONLY
# ============================================================

def ridge_readout(X_train, y_train, X_test):

    mu = X_train.mean(axis=0)
    sd = X_train.std(axis=0)

    sd[sd < 1e-10] = 1.0

    Xt = (X_train - mu) / sd
    Xv = (X_test - mu) / sd

    Xt = np.column_stack([
        Xt,
        np.ones(len(Xt))
    ])

    Xv = np.column_stack([
        Xv,
        np.ones(len(Xv))
    ])

    penalty = np.eye(Xt.shape[1])
    penalty[-1, -1] = 0.0

    w = np.linalg.solve(
        Xt.T @ Xt + penalty,
        Xt.T @ y_train
    )

    scores = Xv @ w

    # Exact ties go to class 0.
    pred = (scores > 0.5).astype(int)

    return pred, scores


def evaluate(X, y, seed):

    rng = np.random.default_rng(seed)

    idx0 = rng.permutation(
        np.where(y == 0)[0]
    )

    idx1 = rng.permutation(
        np.where(y == 1)[0]
    )

    n_train_each = min(
        40,
        len(idx0) // 2,
        len(idx1) // 2
    )

    train_idx = np.concatenate([
        idx0[:n_train_each],
        idx1[:n_train_each]
    ])

    test_idx = np.concatenate([
        idx0[n_train_each:],
        idx1[n_train_each:]
    ])

    pred, scores = ridge_readout(
        X[train_idx],
        y[train_idx],
        X[test_idx]
    )

    acc = balanced_accuracy(
        y[test_idx],
        pred
    )

    pred_counts = [
        int(np.sum(pred == 0)),
        int(np.sum(pred == 1))
    ]

    class_means = [
        X[y == c].mean(axis=0)
        for c in (0, 1)
    ]

    separation = float(
        np.linalg.norm(
            class_means[0] - class_means[1]
        )
    )

    return {
        "balanced_accuracy": acc,

        "predicted_class_counts": pred_counts,

        "class_separation_norm": separation,

        "feature_matrix_norm": float(
            np.linalg.norm(X)
        ),

        "mean_feature_std": float(
            np.mean(X.std(axis=0))
        ),

        "score_min": float(scores.min()),
        "score_max": float(scores.max())
    }


# ============================================================
# ONE CONDITION
# ============================================================

def run_condition(seed, stdp_enabled):

    net = make_network(
        seed,
        stdp_enabled
    )

    calibration = calibrate_homeostasis(net)

    # Homeostasis is frozen after calibration.
    theta_after_calibration = net["theta"].copy()

    # Balanced sequence exposure.
    order = np.tile(
        np.array([0, 1]),
        TRAIN_TRIALS // 2
    )

    net["rng"].shuffle(order)

    for cls in order:

        run_sequence_and_capture(
            net,
            SEQUENCES[int(cls)],
            plasticity=True
        )

    # Measure changed E->E synapses.
    weight_delta = (
        net["W"] - net["W_initial"]
    )

    ee_mask = np.zeros_like(
        net["W"],
        dtype=bool
    )

    ee_mask[:N_E, :N_E] = (
        net["W_initial"][:N_E, :N_E] > 0
    )

    changed = int(
        np.count_nonzero(
            (np.abs(weight_delta) > 1e-9) & ee_mask
        )
    )

    mean_abs_change = (
        float(np.mean(np.abs(weight_delta[ee_mask])))
        if np.any(ee_mask)
        else 0.0
    )

    # Testing: plasticity OFF, homeostasis frozen.
    data, y, symbol_activity = make_dataset(
        net,
        TEST_TRIALS_PER_CLASS,
        seed_offset=seed + 50000
    )

    results = {}

    for delay in DELAYS:

        results[delay] = evaluate(
            data[delay],
            y,
            seed + delay + 100
        )

    # Basic input controls.
    control_A, _ = run_sequence_and_capture(
        net,
        [A],
        plasticity=False
    )

    control_B, _ = run_sequence_and_capture(
        net,
        [B],
        plasticity=False
    )

    # Ensure no numerical corruption.
    assert np.all(np.isfinite(net["W"]))
    assert np.all(np.isfinite(net["v"]))
    assert np.all(np.isfinite(net["syn"]))
    assert np.all(np.isfinite(net["theta"]))

    assert np.all(
        net["theta"] >= THETA_MIN
    )

    assert np.all(
        net["theta"] <= THETA_MAX
    )

    return {
        "seed": seed,
        "stdp": stdp_enabled,

        "calibration": calibration,

        "threshold_drift_after_calibration": float(
            np.max(
                np.abs(
                    net["theta"] - theta_after_calibration
                )
            )
        ),

        "stdp_events": int(
            net["stdp_events"]
        ),

        "changed_ee_synapses": changed,

        "mean_abs_ee_weight_change": mean_abs_change,

        "results": results,

        "mean_symbol_activity": np.mean(
            symbol_activity,
            axis=0
        ).tolist(),

        "A_control_feature_norm": float(
            np.linalg.norm(control_A[0])
        ),

        "B_control_feature_norm": float(
            np.linalg.norm(control_B[0])
        )
    }


# ============================================================
# MAIN EXPERIMENT
# ============================================================

print("=" * 72)
print("NIE EXPERIMENT 004S")
print("NEURAL STATE OBSERVABILITY & HOMEOSTASIS")
print("=" * 72)

print(f"Network: {N_E} excitatory + {N_I} inhibitory")
print(f"Seeds: {SEEDS}")
print(f"Training trials: {TRAIN_TRIALS}")
print("Sequences: AAB vs BAB")
print("Features: recent spikes + membrane voltage + synaptic current")
print(f"Blank delays: {DELAYS}")
print("-" * 72)

all_results = []

for seed in SEEDS:

    for stdp_enabled in (False, True):

        result = run_condition(
            seed,
            stdp_enabled
        )

        all_results.append(result)

        c = result["calibration"]

        print(
            f"\nSEED {seed} | "
            f"STDP {'ON' if stdp_enabled else 'OFF'}"
        )

        print(
            "Calibration:",
            f"rate={c['overall_rate']:.4f}",
            f"E={c['exc_rate']:.4f}",
            f"I={c['inh_rate']:.4f}",
            f"silent={c['silent_fraction']:.3f}"
        )

        print(
            "Thresholds:",
            f"min={c['theta_min']:.3f}",
            f"median={c['theta_median']:.3f}",
            f"max={c['theta_max']:.3f}",
            f"lower_sat={c['theta_lower_sat']:.3f}",
            f"upper_sat={c['theta_upper_sat']:.3f}"
        )

        print(
            "STDP:",
            f"events={result['stdp_events']}",
            f"changed_EE={result['changed_ee_synapses']}",
            f"mean_abs_delta={result['mean_abs_ee_weight_change']:.6f}"
        )

        print(
            "Mean symbol activity:",
            [
                round(x, 5)
                for x in result["mean_symbol_activity"]
            ]
        )

        for delay in DELAYS:

            r = result["results"][delay]

            print(
                f"Delay {delay:>2}: "
                f"BA={r['balanced_accuracy']:.3f} | "
                f"separation={r['class_separation_norm']:.5f} | "
                f"feature_norm={r['feature_matrix_norm']:.5f} | "
                f"feature_std={r['mean_feature_std']:.6f} | "
                f"pred0/pred1={r['predicted_class_counts']}"
            )


# ============================================================
# PAIRED SUMMARY
# ============================================================

print("\n" + "=" * 72)
print("PAIRED SUMMARY")
print("=" * 72)

for delay in DELAYS:

    off = [
        r["results"][delay]["balanced_accuracy"]
        for r in all_results
        if not r["stdp"]
    ]

    on = [
        r["results"][delay]["balanced_accuracy"]
        for r in all_results
        if r["stdp"]
    ]

    sep_off = [
        r["results"][delay]["class_separation_norm"]
        for r in all_results
        if not r["stdp"]
    ]

    sep_on = [
        r["results"][delay]["class_separation_norm"]
        for r in all_results
        if r["stdp"]
    ]

    print(
        f"Delay {delay:>2}: "
        f"OFF accuracy={np.mean(off):.3f}±{np.std(off):.3f} | "
        f"ON accuracy={np.mean(on):.3f}±{np.std(on):.3f} | "
        f"OFF separation={np.mean(sep_off):.5f} | "
        f"ON separation={np.mean(sep_on):.5f}"
    )


# ============================================================
# AUTOMATIC DIAGNOSTIC GATES
# ============================================================

print("\nAUTOMATIC DIAGNOSTIC GATES")

for r in all_results:

    c = r["calibration"]

    e_i_pass = (
        c["exc_rate"] > 0 and
        c["inh_rate"] > 0
    )

    threshold_pass = (
        c["theta_upper_sat"] < 0.20 and
        c["theta_lower_sat"] < 0.20
    )

    observable = all(
        r["results"][d]["feature_matrix_norm"] > 1e-8
        and
        r["results"][d]["mean_feature_std"] > 1e-10
        for d in DELAYS
    )

    print(
        f"seed={r['seed']} "
        f"STDP={'ON' if r['stdp'] else 'OFF'} | "
        f"E/I={'PASS' if e_i_pass else 'FAIL'} | "
        f"threshold={'PASS' if threshold_pass else 'FAIL'} | "
        f"observability={'PASS' if observable else 'FAIL'}"
    )


# ============================================================
# FINAL VALIDATION
# ============================================================

print("\nFINAL VALIDATION")

for r in all_results:

    if not r["stdp"]:
        assert r["stdp_events"] == 0
        assert r["changed_ee_synapses"] == 0

    assert r["threshold_drift_after_calibration"] == 0.0

print("Numerical checks: PASS")
print("STDP-OFF control checks: PASS")
print("Frozen-homeostasis checks: PASS")

print("\nINTERPRETATION RULES")
print("1. Weight changes alone do not prove behavioral learning.")
print("2. Diagnostic decoding is not proof of memory or reasoning.")
print("3. Chance-level decoding means class separation was not demonstrated.")
print("4. Nonzero features with chance decoding mean active state,")
print("   but no demonstrated class information.")
print("5. This fixed-protocol readout is not a generalization benchmark.")

print("\nEXPERIMENT 004S COMPLETE")
print("=" * 72)
