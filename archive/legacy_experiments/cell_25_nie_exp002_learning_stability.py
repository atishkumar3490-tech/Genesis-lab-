
import numpy as np
from copy import deepcopy

# ============================================================
# NEURAL INTELLIGENCE ENGINE
# EXPERIMENT 002 — NEURAL LEARNING & STABILITY VALIDATION
# ============================================================

N_INPUT = 8
N_E = 36
N_I = 12
N_CORE = N_E + N_I

DT = 1.0
TAU_INPUT = 5.0
TAU_CORE = 10.0

THRESHOLD_INPUT = 1.0
INITIAL_THRESHOLD = 1.0

SYMBOL_STEPS = 15
GAP_STEPS = 6
TRIAL_STEPS = SYMBOL_STEPS * 2 + GAP_STEPS

TRAINING_TRIALS = 120
TEST_TRIALS = 20
SEEDS = [11, 22, 33]

STDP_LR = 0.003
TRACE_DECAY = 0.90
TARGET_RATE = 0.06
HOMEOSTASIS_RATE = 0.04

WEIGHT_MIN = 0.02
WEIGHT_MAX = 0.80

print("=" * 66)
print("NEURAL INTELLIGENCE ENGINE")
print("EXPERIMENT 002 — NEURAL LEARNING & STABILITY VALIDATION")
print("=" * 66)


# ------------------------------------------------------------
# 1. INITIAL NETWORK
# ------------------------------------------------------------

def create_network(seed):

    rng = np.random.default_rng(seed)

    # Input neurons: 4 for A, 4 for B
    input_weights = rng.uniform(0.45, 1.0, (N_CORE, N_INPUT))

    # Recurrent core connections
    W = np.zeros((N_CORE, N_CORE))

    excitatory_mask = np.zeros((N_CORE, N_CORE), dtype=bool)

    for target in range(N_CORE):
        for source in range(N_CORE):

            if target == source:
                continue

            if rng.random() < 0.18:

                if source < N_E:
                    W[target, source] = rng.uniform(0.12, 0.32)

                    if target < N_E:
                        excitatory_mask[target, source] = True

                else:
                    W[target, source] = -rng.uniform(0.15, 0.35)

    thresholds = np.full(N_CORE, INITIAL_THRESHOLD)

    return {
        "W": W,
        "input_weights": input_weights,
        "mask": excitatory_mask,
        "thresholds": thresholds
    }


# ------------------------------------------------------------
# 2. SINGLE NEURAL TRIAL
# ------------------------------------------------------------

def run_trial(network, sequence, learning=False):

    W = network["W"]
    Win = network["input_weights"]
    mask = network["mask"]
    thresholds = network["thresholds"]

    # Explicit independent trial reset
    v_input = np.zeros(N_INPUT)
    v_core = np.zeros(N_CORE)

    pre_trace = np.zeros(N_CORE)
    post_trace = np.zeros(N_CORE)

    previous_input_spikes = np.zeros(N_INPUT)
    previous_core_spikes = np.zeros(N_CORE)

    total_core_spikes = np.zeros(N_CORE)

    phase_counts = np.zeros((2, N_CORE))

    for t in range(TRIAL_STEPS):

        # Which symbol is currently being presented?
        active_symbol = None
        phase = None

        if t < SYMBOL_STEPS:
            active_symbol = sequence[0]
            phase = 0

        elif t >= SYMBOL_STEPS + GAP_STEPS:
            active_symbol = sequence[1]
            phase = 1

        # Input neuron activity
        input_current = np.zeros(N_INPUT)

        if active_symbol == "A":
            input_current[:4] = 1.65

        elif active_symbol == "B":
            input_current[4:] = 1.65

        v_input += (-v_input + input_current) / TAU_INPUT

        input_spikes = (v_input >= THRESHOLD_INPUT).astype(float)
        v_input[input_spikes > 0] = 0.0

        # Core receives input and recurrent neural signals
        recurrent_current = W @ previous_core_spikes
        external_current = Win @ input_spikes

        core_current = recurrent_current + external_current

        v_core += (-v_core + core_current) / TAU_CORE

        core_spikes = (v_core >= thresholds).astype(float)
        v_core[core_spikes > 0] = 0.0

        total_core_spikes += core_spikes

        if phase is not None:
            phase_counts[phase] += core_spikes

        # ----------------------------------------------------
        # STDP: pair-based, excitatory-to-excitatory only
        # ----------------------------------------------------

        if learning:

            potentiation = np.outer(core_spikes, pre_trace)
            depression = np.outer(post_trace, previous_core_spikes)

            delta = STDP_LR * (potentiation - depression)

            W[mask] += delta[mask]

            W[mask] = np.clip(
                W[mask],
                WEIGHT_MIN,
                WEIGHT_MAX
            )

        # Update traces after plasticity
        pre_trace *= TRACE_DECAY
        post_trace *= TRACE_DECAY

        pre_trace += core_spikes
        post_trace += core_spikes

        previous_input_spikes = input_spikes
        previous_core_spikes = core_spikes

    # Per-neuron firing rate
    firing_rates = total_core_spikes / TRIAL_STEPS

    # Correct per-neuron homeostasis
    if learning:

        thresholds += HOMEOSTASIS_RATE * (
            firing_rates - TARGET_RATE
        )

        thresholds[:] = np.clip(
            thresholds,
            0.70,
            1.60
        )

    features = phase_counts.flatten()

    return {
        "features": features,
        "spikes": total_core_spikes,
        "rates": firing_rates
    }


# ------------------------------------------------------------
# 3. EVALUATION
# ------------------------------------------------------------

def evaluate(network, sequences, trials=TEST_TRIALS):

    results = {}

    for sequence in sequences:

        all_features = []
        all_spikes = []
        all_rates = []

        for _ in range(trials):

            result = run_trial(
                network,
                sequence,
                learning=False
            )

            all_features.append(result["features"])
            all_spikes.append(result["spikes"])
            all_rates.append(result["rates"])

        results[sequence] = {
            "features": np.array(all_features),
            "spikes": np.array(all_spikes),
            "rates": np.array(all_rates)
        }

    return results


def separation_score(results, seq1, seq2):

    a = results[seq1]["features"].mean(axis=0)
    b = results[seq2]["features"].mean(axis=0)

    distance = np.linalg.norm(a - b)

    normalizer = (
        np.linalg.norm(a) +
        np.linalg.norm(b) +
        1e-9
    )

    return distance / normalizer


def cosine_similarity(a, b):

    denominator = (
        np.linalg.norm(a) *
        np.linalg.norm(b)
        + 1e-9
    )

    return float(np.dot(a, b) / denominator)


# ------------------------------------------------------------
# 4. TRAINING
# ------------------------------------------------------------

def train_network(network, learning_enabled, seed):

    rng = np.random.default_rng(seed + 5000)

    sequences = (
        [("A", "B")] * (TRAINING_TRIALS // 2) +
        [("B", "A")] * (TRAINING_TRIALS // 2)
    )

    rng.shuffle(sequences)

    total_training_spikes = 0

    for index, sequence in enumerate(sequences):

        result = run_trial(
            network,
            sequence,
            learning=learning_enabled
        )

        total_training_spikes += result["spikes"].sum()

        if (index + 1) % 40 == 0:

            print(
                f"  Trial {index + 1:3d}/{TRAINING_TRIALS} | "
                f"Spikes: {int(total_training_spikes)}"
            )

    return total_training_spikes


# ------------------------------------------------------------
# 5. METRICS AND AUDIT
# ------------------------------------------------------------

def network_audit(initial, final, results):

    initial_W = initial["W"]
    final_W = final["W"]

    changed = np.abs(final_W - initial_W) > 1e-8

    rates = np.concatenate([
        results[s]["rates"] for s in results
    ], axis=0)

    all_spikes = np.concatenate([
        results[s]["spikes"] for s in results
    ], axis=0)

    return {
        "connections": int(np.count_nonzero(initial_W)),
        "changed": int(np.count_nonzero(changed)),
        "mean_weight": float(np.mean(np.abs(final_W))),
        "min_threshold": float(np.min(final["thresholds"])),
        "max_threshold": float(np.max(final["thresholds"])),
        "mean_rate": float(np.mean(rates)),
        "silent_fraction": float(np.mean(rates == 0)),
        "mean_spikes": float(np.mean(np.sum(all_spikes, axis=1)))
    }


# ------------------------------------------------------------
# 6. MAIN EXPERIMENT
# ------------------------------------------------------------

all_results = []

for seed in SEEDS:

    print("\n" + "=" * 66)
    print(f"RANDOM SEED: {seed}")
    print("=" * 66)

    initial = create_network(seed)

    # Both modes start with identical initial parameters
    initial_stdp = deepcopy(initial)
    initial_control = deepcopy(initial)

    test_sequences = [
        ("A", "B"),
        ("B", "A"),
        ("A", "A"),
        ("B", "B")
    ]

    print("\nPHASE 1 — BASELINE")

    baseline = evaluate(
        initial_stdp,
        test_sequences
    )

    baseline_sep = separation_score(
        baseline,
        ("A", "B"),
        ("B", "A")
    )

    baseline_novel = separation_score(
        baseline,
        ("A", "A"),
        ("B", "B")
    )

    print(f"AB vs BA separation: {baseline_sep:.5f}")
    print(f"AA vs BB separation: {baseline_novel:.5f}")

    # -----------------------------------------------
    # STDP ENABLED
    # -----------------------------------------------

    print("\nPHASE 2 — STDP ON")

    stdp_training_spikes = train_network(
        initial_stdp,
        True,
        seed
    )

    stdp_results = evaluate(
        initial_stdp,
        test_sequences
    )

    stdp_sep = separation_score(
        stdp_results,
        ("A", "B"),
        ("B", "A")
    )

    stdp_novel = separation_score(
        stdp_results,
        ("A", "A"),
        ("B", "B")
    )

    # -----------------------------------------------
    # CONTROL: STDP DISABLED
    # -----------------------------------------------

    print("\nPHASE 3 — STDP OFF CONTROL")

    control_training_spikes = train_network(
        initial_control,
        False,
        seed
    )

    control_results = evaluate(
        initial_control,
        test_sequences
    )

    control_sep = separation_score(
        control_results,
        ("A", "B"),
        ("B", "A")
    )

    control_novel = separation_score(
        control_results,
        ("A", "A"),
        ("B", "B")
    )

    # -----------------------------------------------
    # AUDIT
    # -----------------------------------------------

    stdp_audit = network_audit(
        initial,
        initial_stdp,
        stdp_results
    )

    control_audit = network_audit(
        initial,
        initial_control,
        control_results
    )

    print("\nPHASE 4 — RESULTS")

    print(f"Baseline AB/BA separation : {baseline_sep:.5f}")
    print(f"STDP ON AB/BA separation  : {stdp_sep:.5f}")
    print(f"STDP OFF separation       : {control_sep:.5f}")

    print(f"\nBaseline AA/BB separation : {baseline_novel:.5f}")
    print(f"STDP ON AA/BB separation  : {stdp_novel:.5f}")
    print(f"STDP OFF AA/BB separation: {control_novel:.5f}")

    print("\nPHASE 5 — NETWORK AUDIT")

    for name, audit in [
        ("STDP ON", stdp_audit),
        ("STDP OFF", control_audit)
    ]:

        print(f"\n{name}")

        for key, value in audit.items():
            print(f"{key:20s}: {value}")

    all_results.append({
        "seed": seed,
        "baseline": baseline_sep,
        "stdp": stdp_sep,
        "control": control_sep,
        "baseline_novel": baseline_novel,
        "stdp_novel": stdp_novel,
        "control_novel": control_novel,
        "audit": stdp_audit,
        "control_audit": control_audit
    })


# ------------------------------------------------------------
# 7. FINAL MULTI-SEED REPORT
# ------------------------------------------------------------

print("\n" + "=" * 66)
print("FINAL MULTI-SEED VALIDATION REPORT")
print("=" * 66)

baseline_values = np.array([
    x["baseline"] for x in all_results
])

stdp_values = np.array([
    x["stdp"] for x in all_results
])

control_values = np.array([
    x["control"] for x in all_results
])

print("\nAB vs BA SEQUENCE SEPARATION")

print(
    f"Baseline : {baseline_values.mean():.5f} "
    f"+/- {baseline_values.std():.5f}"
)

print(
    f"STDP ON  : {stdp_values.mean():.5f} "
    f"+/- {stdp_values.std():.5f}"
)

print(
    f"STDP OFF : {control_values.mean():.5f} "
    f"+/- {control_values.std():.5f}"
)

improvements = stdp_values - control_values

print("\nSTDP EFFECT OVER CONTROL")

print(f"Mean difference: {improvements.mean():.5f}")
print(f"Positive seeds: {np.sum(improvements > 0)}/{len(SEEDS)}")

print("\nNOVEL SEQUENCE COMPARISON: AA vs BB")

for result in all_results:

    print(
        f"Seed {result['seed']} | "
        f"Baseline {result['baseline_novel']:.4f} | "
        f"STDP {result['stdp_novel']:.4f} | "
        f"Control {result['control_novel']:.4f}"
    )

# Basic activity stability check
mean_rates = np.array([
    x["audit"]["mean_rate"] for x in all_results
])

silent_fractions = np.array([
    x["audit"]["silent_fraction"] for x in all_results
])

print("\nSTABILITY")

print(f"Mean firing rate: {mean_rates.mean():.5f}")
print(f"Silent neuron fraction: {silent_fractions.mean():.3f}")

if np.any(mean_rates > 0.50):
    print("WARNING: Excessively high average activity detected.")

elif np.all(mean_rates < 0.001):
    print("WARNING: Network may be nearly silent.")

else:
    print("No obvious population-wide activity collapse detected.")

if improvements.mean() > 0 and np.sum(improvements > 0) >= 2:

    print("\nPRELIMINARY RESULT:")
    print("STDP shows a positive sequence-separation effect.")
    print("Further statistical and robustness validation is required.")

elif improvements.mean() < 0:

    print("\nPRELIMINARY RESULT:")
    print("STDP did not improve sequence separation in this experiment.")

else:

    print("\nPRELIMINARY RESULT:")
    print("No convincing STDP advantage demonstrated.")

print("\nEXPERIMENT 002 FINISHED")
print("=" * 66)
