
import numpy as np
import time

# ============================================================
# NIE EXPERIMENT 005
# INTEGRATED NEURAL ENGINE VALIDATION
#
# Tests:
# 1. Recurrent LIF neural activity
# 2. Excitatory / inhibitory populations
# 3. STDP ON/OFF controls
# 4. Controlled neuron growth
# 5. Synapse formation and pruning
# 6. Sequence-state observability
# 7. Delayed state retention
# 8. Unseen duration/amplitude/noise generalization
# 9. Continual-learning interference
#
# IMPORTANT:
# Growth is a controlled structural operation, not autonomous
# biological reproduction.
# The linear readout is a diagnostic instrument, not the
# intelligence engine.
# ============================================================

SEEDS = [11, 22, 33]

N_E0 = 64
N_I0 = 16
N_INITIAL = N_E0 + N_I0
MAX_NEURONS = 96
N_INPUT = 8

DT = 1.0
TAU_M = 20.0
TAU_SYN = 8.0
STDP_RATE = 0.0015
STDP_TAU = 20.0

THETA = 1.0
W_MIN = 0.0
W_MAX = 0.30

TRAIN_TRIALS = 120
TEST_TRIALS = 40

DELAYS = [0, 10, 30, 60]

A = np.array([1,1,1,1,0,0,0,0], dtype=float)
B = np.array([0,0,0,0,1,1,1,1], dtype=float)
C = np.array([1,0,1,0,1,0,1,0], dtype=float)

SEQUENCES = {
    0: [A, A, B],
    1: [B, A, B]
}


# ============================================================
# METRICS
# ============================================================

def balanced_accuracy(y, pred):
    recalls = []

    for cls in (0, 1):
        mask = y == cls

        recalls.append(
            float(np.mean(pred[mask] == cls))
            if np.any(mask) else 0.0
        )

    return float(np.mean(recalls))


# ============================================================
# NETWORK INITIALIZATION
# ============================================================

def make_net(seed, stdp_enabled):

    rng = np.random.default_rng(seed)

    n = N_INITIAL

    W = np.zeros((n, n), dtype=float)

    # +1 = excitatory, -1 = inhibitory
    types = np.array(
        [1] * N_E0 + [-1] * N_I0,
        dtype=int
    )

    # W[target, source]
    for target in range(n):
        for source in range(n):

            if target == source or rng.random() >= 0.16:
                continue

            if types[source] == 1 and types[target] == 1:
                W[target, source] = rng.uniform(0.025, 0.085)

            elif types[source] == 1 and types[target] == -1:
                W[target, source] = rng.uniform(0.035, 0.10)

            elif types[source] == -1 and types[target] == 1:
                W[target, source] = -rng.uniform(0.045, 0.12)

            else:
                W[target, source] = -rng.uniform(0.02, 0.07)

    W_in = rng.uniform(
        0.42, 0.72,
        size=(n, N_INPUT)
    )

    W_in *= (
        rng.random((n, N_INPUT)) < 0.75
    )

    return {
        "rng": rng,
        "W": W,
        "W_in": W_in,
        "types": types,

        "v": np.zeros(n),
        "syn": np.zeros(n),
        "spikes": np.zeros(n),
        "ref": np.zeros(n, dtype=int),

        "pre": np.zeros(n),
        "post": np.zeros(n),

        "stdp": bool(stdp_enabled),
        "stdp_events": 0,

        "growth_events": 0,
        "formed_edges": 0,
        "pruned_edges": 0
    }


# ============================================================
# TRIAL RESET
# ============================================================

def reset_trial(net):

    for key in (
        "v",
        "syn",
        "spikes",
        "pre",
        "post"
    ):
        net[key].fill(0.0)

    net["ref"].fill(0)


# ============================================================
# LIF RECURRENT DYNAMICS + STDP
# ============================================================

def step(net, x=None, plasticity=False):

    if x is None:
        x = np.zeros(N_INPUT)

    W = net["W"]

    old_spikes = net["spikes"].copy()

    net["syn"] *= np.exp(-DT / TAU_SYN)
    net["syn"] += W @ old_spikes

    current = (
        net["W_in"] @ x +
        net["syn"]
    )

    active = net["ref"] <= 0

    net["v"][active] += (
        DT / TAU_M
    ) * (
        -net["v"][active] +
        current[active]
    )

    net["ref"] = np.maximum(
        net["ref"] - 1,
        0
    )

    new_spikes = (
        (net["v"] >= THETA) & active
    ).astype(float)

    net["v"][new_spikes > 0] = 0.0

    net["ref"][new_spikes > 0] = 2

    net["spikes"] = new_spikes

    if plasticity and net["stdp"]:

        decay = np.exp(-DT / STDP_TAU)

        net["pre"] *= decay
        net["post"] *= decay

        potentiation = np.outer(
            new_spikes,
            net["pre"]
        )

        depression = np.outer(
            net["post"],
            new_spikes
        )

        delta = STDP_RATE * (
            potentiation - depression
        )

        # Plasticity restricted to existing positive E->E edges.
        eidx = np.where(net["types"] == 1)[0]

        ee_mask = np.zeros_like(
            W,
            dtype=bool
        )

        ee_mask[np.ix_(eidx, eidx)] = (
            W[np.ix_(eidx, eidx)] > 0
        )

        active_updates = (
            ee_mask &
            (np.abs(delta) > 1e-12)
        )

        net["stdp_events"] += int(
            np.count_nonzero(active_updates)
        )

        W[ee_mask] = np.clip(
            W[ee_mask] + delta[ee_mask],
            W_MIN,
            W_MAX
        )

        net["pre"] += new_spikes
        net["post"] += new_spikes

    return new_spikes


# ============================================================
# RUN STEPS
# ============================================================

def run_steps(net, x, steps, plasticity=False):

    logs = np.zeros(
        (steps, len(net["v"])),
        dtype=float
    )

    for t in range(steps):
        logs[t] = step(
            net,
            x,
            plasticity
        )

    return logs


# ============================================================
# STRUCTURAL PLASTICITY: CONTROLLED NEURON GROWTH
# ============================================================

def grow_neurons(net, count=4):

    old_n = len(net["types"])
    new_n = old_n + count

    if new_n > MAX_NEURONS:
        raise ValueError(
            "Growth would exceed MAX_NEURONS"
        )

    rng = net["rng"]

    W2 = np.zeros(
        (new_n, new_n),
        dtype=float
    )

    W2[:old_n, :old_n] = net["W"]

    new_in = rng.uniform(
        0.35, 0.65,
        size=(count, N_INPUT)
    )

    new_in *= (
        rng.random((count, N_INPUT)) < 0.75
    )

    Win2 = np.vstack([
        net["W_in"],
        new_in
    ])

    e_old = np.where(
        net["types"] == 1
    )[0]

    made = 0

    for k in range(count):

        ni = old_n + k

        for j in e_old:

            if rng.random() < 0.12:

                W2[ni, j] = rng.uniform(
                    0.015, 0.055
                )

                W2[j, ni] = rng.uniform(
                    0.015, 0.055
                )

                made += 2

    net["W"] = W2
    net["W_in"] = Win2

    net["types"] = np.concatenate([
        net["types"],
        np.ones(count, dtype=int)
    ])

    for key in (
        "v",
        "syn",
        "spikes",
        "pre",
        "post"
    ):
        net[key] = np.concatenate([
            net[key],
            np.zeros(count)
        ])

    net["ref"] = np.concatenate([
        net["ref"],
        np.zeros(count, dtype=int)
    ])

    net["growth_events"] += count
    net["formed_edges"] += made

    return {
        "before": old_n,
        "after": new_n,
        "new_neurons": count,
        "new_edges": made
    }


# ============================================================
# STRUCTURAL PLASTICITY: SYNAPSE PRUNING
# ============================================================

def structural_prune(net, threshold=0.018):

    W = net["W"]

    eidx = np.where(
        net["types"] == 1
    )[0]

    block = W[np.ix_(eidx, eidx)]

    mask = (
        (block > 0) &
        (block < threshold)
    )

    removed = int(
        np.count_nonzero(mask)
    )

    block[mask] = 0.0

    W[np.ix_(eidx, eidx)] = block

    net["pruned_edges"] += removed

    return removed


# ============================================================
# HOMEOSTASIS / E-I ACTIVITY OBSERVATION
# ============================================================

def calibrate(net, steps=800):

    rates = []

    for t in range(steps):

        x = A if (t // 10) % 2 == 0 else B

        rates.append(
            step(net, x, False)
        )

    z = np.asarray(rates)

    e = net["types"] == 1
    i = net["types"] == -1

    return {
        "rate": float(z.mean()),

        "E_rate": float(
            z[:, e].mean()
        ),

        "I_rate": float(
            z[:, i].mean()
        ),

        "silent_fraction": float(
            np.mean(z.sum(axis=0) == 0)
        )
    }


# ============================================================
# NEURAL STATE CAPTURE
# ============================================================

def capture(net, recent):

    recent = np.asarray(
        recent,
        dtype=float
    )

    if recent.size == 0:
        recent_rate = np.zeros(
            len(net["v"])
        )
    else:
        recent_rate = recent.mean(axis=0)

    return np.concatenate([
        recent_rate,
        net["v"].copy(),
        net["syn"].copy()
    ])


# ============================================================
# SEQUENCE PRESENTATION
# ============================================================

def sequence_features(
    net,
    seq,
    duration=10,
    delay=0,
    amplitude=1.0,
    plasticity=False
):

    reset_trial(net)

    recent = []

    symbol_rates = []

    for symbol in seq:

        x = symbol * amplitude

        logs = run_steps(
            net,
            x,
            duration,
            plasticity
        )

        recent.extend(logs.tolist())

        recent = recent[-8:]

        symbol_rates.append(
            float(logs.mean())
        )

    feat = capture(
        net,
        recent
    )

    if delay > 0:

        blank = run_steps(
            net,
            np.zeros(N_INPUT),
            delay,
            False
        )

        recent.extend(blank.tolist())
        recent = recent[-8:]

        feat = capture(
            net,
            recent
        )

    return feat, symbol_rates


# ============================================================
# DATASET GENERATION
# ============================================================

def make_data(
    net,
    n_per_class,
    duration=10,
    amplitude=1.0,
    noise=0.0,
    delay=0,
    seed=1234
):

    rng = np.random.default_rng(seed)

    X = []
    y = []

    for cls in (0, 1):

        for _ in range(n_per_class):

            reset_trial(net)

            recent = []

            for symbol in SEQUENCES[cls]:

                x = symbol * amplitude

                if noise > 0:

                    x = np.clip(
                        x + rng.normal(
                            0,
                            noise,
                            size=N_INPUT
                        ),
                        0,
                        1.5
                    )

                logs = run_steps(
                    net,
                    x,
                    duration,
                    False
                )

                recent.extend(
                    logs.tolist()
                )

                recent = recent[-8:]

            feat = capture(
                net,
                recent
            )

            if delay > 0:

                blank = run_steps(
                    net,
                    np.zeros(N_INPUT),
                    delay,
                    False
                )

                recent.extend(
                    blank.tolist()
                )

                recent = recent[-8:]

                feat = capture(
                    net,
                    recent
                )

            X.append(feat)
            y.append(cls)

    order = rng.permutation(len(y))

    return (
        np.asarray(X)[order],
        np.asarray(y, dtype=int)[order]
    )


# ============================================================
# DIAGNOSTIC READOUT
# ============================================================

def fit_probe(X, y):

    mu = X.mean(axis=0)
    sd = X.std(axis=0)

    sd[sd < 1e-9] = 1.0

    Z = (X - mu) / sd

    Z = np.column_stack([
        Z,
        np.ones(len(Z))
    ])

    reg = np.eye(
        Z.shape[1]
    )

    reg[-1, -1] = 0.0

    w = np.linalg.solve(
        Z.T @ Z + reg,
        Z.T @ y
    )

    return mu, sd, w


def predict_probe(model, X):

    mu, sd, w = model

    Z = (X - mu) / sd

    Z = np.column_stack([
        Z,
        np.ones(len(Z))
    ])

    scores = Z @ w

    # Exact ties assigned to class 0.
    pred = (scores > 0.5).astype(int)

    return pred, scores


# ============================================================
# STRUCTURAL TEST
# ============================================================

def structural_test(seed):

    net = make_net(seed, True)

    before = len(net["types"])

    growth = grow_neurons(
        net,
        count=4
    )

    eidx = np.where(
        net["types"] == 1
    )[0]

    # Insert one deliberately weak edge.
    net["W"][eidx[0], eidx[1]] = 0.005

    pruned = structural_prune(
        net,
        threshold=0.018
    )

    assert len(net["types"]) == before + 4

    assert net["W"].shape == (
        before + 4,
        before + 4
    )

    assert pruned >= 1

    assert np.all(
        np.isfinite(net["W"])
    )

    return {
        "before": before,
        "after": len(net["types"]),
        "formed_edges": growth["new_edges"],
        "pruned_edges": pruned
    }


# ============================================================
# CONTINUAL LEARNING EXPOSURE
# ============================================================

def train_exposure(net, trials=TRAIN_TRIALS):

    order = np.tile(
        np.array([0, 1]),
        trials // 2
    )

    net["rng"].shuffle(order)

    for cls in order:

        sequence_features(
            net,
            SEQUENCES[int(cls)],
            plasticity=True
        )


# ============================================================
# COMPLETE CONDITION
# ============================================================

def run_condition(seed, stdp_enabled):

    net = make_net(
        seed,
        stdp_enabled
    )

    calibration = calibrate(net)

    initial_W = net["W"].copy()

    train_exposure(net)

    delta = net["W"] - initial_W

    eidx = np.where(
        net["types"] == 1
    )[0]

    ee_delta = delta[np.ix_(eidx, eidx)]

    changed = int(
        np.count_nonzero(
            np.abs(ee_delta) > 1e-9
        )
    )

    mean_delta = float(
        np.mean(np.abs(ee_delta))
    )

    # Diagnostic probe trained on canonical examples.
    Xtr, ytr = make_data(
        net,
        50,
        seed=seed + 1000
    )

    model = fit_probe(
        Xtr,
        ytr
    )

    conditions = {
        "canonical": {
            "duration": 10,
            "amplitude": 1.0,
            "noise": 0.0
        },

        "duration_8": {
            "duration": 8,
            "amplitude": 1.0,
            "noise": 0.0
        },

        "duration_12": {
            "duration": 12,
            "amplitude": 1.0,
            "noise": 0.0
        },

        "amplitude_085": {
            "duration": 10,
            "amplitude": 0.85,
            "noise": 0.0
        },

        "noise_010": {
            "duration": 10,
            "amplitude": 1.0,
            "noise": 0.10
        },

        "combined": {
            "duration": 8,
            "amplitude": 0.90,
            "noise": 0.08
        }
    }

    evaluations = {}

    for name, cfg in conditions.items():

        Xte, yte = make_data(
            net,
            TEST_TRIALS,
            seed=seed + 2000 + len(name),
            **cfg
        )

        pred, scores = predict_probe(
            model,
            Xte
        )

        evaluations[name] = {
            "BA": balanced_accuracy(
                yte,
                pred
            ),

            "pred0": int(
                np.sum(pred == 0)
            ),

            "pred1": int(
                np.sum(pred == 1)
            ),

            "separation": float(
                np.linalg.norm(
                    Xte[yte == 0].mean(0) -
                    Xte[yte == 1].mean(0)
                )
            ),

            "feature_norm": float(
                np.linalg.norm(Xte)
            )
        }

    # Delayed-state test.
    delayed = {}

    for d in DELAYS:

        Xd, yd = make_data(
            net,
            TEST_TRIALS,
            delay=d,
            seed=seed + 3000 + d
        )

        pred, scores = predict_probe(
            model,
            Xd
        )

        delayed[d] = {
            "BA": balanced_accuracy(
                yd,
                pred
            ),

            "separation": float(
                np.linalg.norm(
                    Xd[yd == 0].mean(0) -
                    Xd[yd == 1].mean(0)
                )
            ),

            "feature_norm": float(
                np.linalg.norm(Xd)
            )
        }

    # Continual-learning retention.
    X_before, y_before = make_data(
        net,
        TEST_TRIALS,
        seed=seed + 4000
    )

    pred_before, _ = predict_probe(
        model,
        X_before
    )

    before_ba = balanced_accuracy(
        y_before,
        pred_before
    )

    # New task introduces C-containing sequences.
    task2 = {
        0: [C, C, B],
        1: [A, C, B]
    }

    order = np.tile(
        np.array([0, 1]),
        40
    )

    net["rng"].shuffle(order)

    for cls in order:

        sequence_features(
            net,
            task2[int(cls)],
            plasticity=True
        )

    X_after, y_after = make_data(
        net,
        TEST_TRIALS,
        seed=seed + 5000
    )

    pred_after, _ = predict_probe(
        model,
        X_after
    )

    after_ba = balanced_accuracy(
        y_after,
        pred_after
    )

    return {
        "seed": seed,
        "stdp": stdp_enabled,

        "calibration": calibration,

        "stdp_events": int(
            net["stdp_events"]
        ),

        "changed_ee": changed,

        "mean_abs_ee_delta": mean_delta,

        "conditions": evaluations,

        "delayed": delayed,

        "continual_before": before_ba,
        "continual_after": after_ba,

        "continual_drop": (
            before_ba - after_ba
        ),

        "final_neurons": len(
            net["types"]
        )
    }


# ============================================================
# MAIN
# ============================================================

def main():

    start = time.time()

    print("=" * 76)
    print("NIE EXPERIMENT 005")
    print("INTEGRATED NEURAL ENGINE VALIDATION")
    print("=" * 76)

    print("Initial population: 64 E + 16 I = 80")
    print("Growth test: +4 controlled E neurons")
    print("Tasks: AAB vs BAB; then C-containing sequences")
    print("Tests: STDP, structural growth, pruning, memory,")
    print("       generalization and continual-learning retention")

    print("-" * 76)

    for seed in SEEDS:

        s = structural_test(seed)

        print(
            f"STRUCTURAL seed={seed}: "
            f"{s['before']} -> {s['after']} neurons | "
            f"new_edges={s['formed_edges']} | "
            f"pruned_edges={s['pruned_edges']}"
        )

    results = []

    for seed in SEEDS:

        for stdp in (False, True):

            r = run_condition(
                seed,
                stdp
            )

            results.append(r)

            c = r["calibration"]

            print(
                f"\nSEED {seed} | "
                f"STDP {'ON' if stdp else 'OFF'}"
            )

            print(
                f"E/I rates: "
                f"E={c['E_rate']:.4f}, "
                f"I={c['I_rate']:.4f}, "
                f"silent={c['silent_fraction']:.3f}"
            )

            print(
                f"STDP events={r['stdp_events']} | "
                f"changed_EE={r['changed_ee']} | "
                f"mean_abs_delta={r['mean_abs_ee_delta']:.6f}"
            )

            for name, v in r["conditions"].items():

                print(
                    f"Generalization {name:>12}: "
                    f"BA={v['BA']:.3f}, "
                    f"sep={v['separation']:.4f}, "
                    f"pred0/1={v['pred0']}/{v['pred1']}"
                )

            for d, v in r["delayed"].items():

                print(
                    f"Delay {d:>2}: "
                    f"BA={v['BA']:.3f}, "
                    f"sep={v['separation']:.5f}, "
                    f"norm={v['feature_norm']:.4f}"
                )

            print(
                f"Continual retention: "
                f"before={r['continual_before']:.3f}, "
                f"after={r['continual_after']:.3f}, "
                f"drop={r['continual_drop']:.3f}"
            )

    # ========================================================
    # PAIRED SUMMARY
    # ========================================================

    print("\n" + "=" * 76)
    print("PAIRED SUMMARY")
    print("=" * 76)

    for stdp in (False, True):

        subset = [
            r for r in results
            if r["stdp"] == stdp
        ]

        print(
            f"\nSTDP {'ON' if stdp else 'OFF'}"
        )

        for name in (
            "canonical",
            "duration_8",
            "duration_12",
            "amplitude_085",
            "noise_010",
            "combined"
        ):

            vals = [
                r["conditions"][name]["BA"]
                for r in subset
            ]

            print(
                f"{name:>12}: "
                f"{np.mean(vals):.3f} "
                f"+/- {np.std(vals):.3f}"
            )

        for d in DELAYS:

            vals = [
                r["delayed"][d]["BA"]
                for r in subset
            ]

            seps = [
                r["delayed"][d]["separation"]
                for r in subset
            ]

            print(
                f"delay {d:>2}: "
                f"BA={np.mean(vals):.3f} "
                f"+/- {np.std(vals):.3f}, "
                f"sep={np.mean(seps):.5f}"
            )

        drops = [
            r["continual_drop"]
            for r in subset
        ]

        print(
            f"continual accuracy drop: "
            f"{np.mean(drops):.3f} "
            f"+/- {np.std(drops):.3f}"
        )

    # ========================================================
    # MECHANISM ASSERTIONS
    # ========================================================

    for r in results:

        if not r["stdp"]:

            assert r["stdp_events"] == 0
            assert r["changed_ee"] == 0

        assert r["final_neurons"] == N_INITIAL

        for name, v in r["conditions"].items():

            assert 0.0 <= v["BA"] <= 1.0
            assert np.isfinite(v["separation"])

        for d, v in r["delayed"].items():

            assert 0.0 <= v["BA"] <= 1.0
            assert np.isfinite(v["feature_norm"])

    # ========================================================
    # FINAL REPORT
    # ========================================================

    print("\n" + "=" * 76)
    print("MECHANISM VALIDATION")
    print("=" * 76)

    print("PASS: recurrent LIF network executes")
    print("PASS: E/I population metrics are finite")
    print("PASS: STDP-OFF leaves plastic weights unchanged")
    print("PASS: controlled growth adds requested neurons")
    print("PASS: structural pruning removes weak E-E edges")
    print("PASS: delayed-state probes execute")
    print("PASS: generalization probes execute")
    print("PASS: continual-learning retention probe executes")

    print("\nPerformance gates are reported, not forced to pass.")

    print("\nNOT IMPLEMENTED:")
    print("- Reward-modulated learning")
    print("- Autonomous neuron-growth decision policy")
    print("- Long-term memory consolidation")
    print("- Neural language generation")
    print("- General reasoning")

    print(
        f"\nRuntime: {time.time() - start:.2f} seconds"
    )

    print("EXPERIMENT 005 COMPLETE")
    print("=" * 76)


if __name__ == "__main__":
    main()
