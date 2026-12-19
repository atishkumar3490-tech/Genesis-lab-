
# ================================================================
# NEURAL INTELLIGENCE ENGINE
# EXPERIMENT 002R
# CONTROLLED NEURAL LEARNING & STABILITY VALIDATION
# ================================================================
#
# Architecture:
#   8 independent input neurons
#   36 excitatory core neurons
#   12 inhibitory core neurons
#
# Four controlled modes:
#   A: STDP OFF, Homeostasis OFF
#   B: STDP OFF, Homeostasis ON
#   C: STDP ON,  Homeostasis OFF
#   D: STDP ON,  Homeostasis ON
#
# Training:
#   Unlabelled AB and BA sequences
#
# Testing:
#   AB, BA, AA, BB
#   Context-dependent second-symbol response
#
# No external LLM, no pretrained model, no labels.
# ================================================================

import numpy as np
from copy import deepcopy
import time

START_TIME = time.time()

# ---------------- CONFIGURATION ----------------

N_INPUT = 8
N_E = 36
N_I = 12
N_CORE = N_E + N_I

SEEDS = [11, 22, 33]

TRAINING_TRIALS = 120
TEST_TRIALS = 25

SYMBOL_STEPS = 18
GAP_STEPS = 8
TRIAL_STEPS = SYMBOL_STEPS * 2 + GAP_STEPS

INPUT_TAU = 3.0
CORE_TAU = 4.5

INPUT_CURRENT = 2.0
INPUT_THRESHOLD = 1.0
CORE_THRESHOLD = 0.95

STDP_LR = 0.002
TRACE_DECAY = 0.88

TARGET_RATE = 0.12
HOMEOSTASIS_RATE = 0.025

WEIGHT_MIN = 0.02
WEIGHT_MAX = 0.50

THRESHOLD_MIN = 0.65
THRESHOLD_MAX = 1.60

MODES = {
    "A": {"stdp": False, "homeostasis": False},
    "B": {"stdp": False, "homeostasis": True},
    "C": {"stdp": True,  "homeostasis": False},
    "D": {"stdp": True,  "homeostasis": True},
}

TRAIN_SEQUENCES = [("A", "B"), ("B", "A")]
TEST_SEQUENCES = [
    ("A", "B"),
    ("B", "A"),
    ("A", "A"),
    ("B", "B")
]

print("=" * 68)
print("NEURAL INTELLIGENCE ENGINE")
print("EXPERIMENT 002R — CONTROLLED VALIDATION")
print("=" * 68)

print("Input neurons:", N_INPUT)
print("Excitatory neurons:", N_E)
print("Inhibitory neurons:", N_I)
print("Core neurons:", N_CORE)
print("Training trials:", TRAINING_TRIALS)
print("Random seeds:", SEEDS)


# ================================================================
# 1. NETWORK CREATION
# ================================================================

def create_network(seed):

    rng = np.random.default_rng(seed)

    W = np.zeros((N_CORE, N_CORE), dtype=float)
    plastic_mask = np.zeros((N_CORE, N_CORE), dtype=bool)

    # Recurrent connectivity
    for target in range(N_CORE):
        for source in range(N_CORE):

            if target == source:
                continue

            if rng.random() < 0.16:

                if source < N_E:

                    W[target, source] = rng.uniform(0.06, 0.16)

                    # Only E -> E connections are plastic
                    if target < N_E:
                        plastic_mask[target, source] = True

                else:

                    # Inhibitory presynaptic neurons
                    W[target, source] = -rng.uniform(0.15, 0.30)

    # Separate input projections
    Win = rng.uniform(
        0.22,
        0.45,
        size=(N_CORE, N_INPUT)
    )

    thresholds = np.full(N_CORE, CORE_THRESHOLD)

    return {
        "W": W,
        "Win": Win,
        "plastic_mask": plastic_mask,
        "thresholds": thresholds
    }


# ================================================================
# 2. ONE TRIAL OF NEURAL ACTIVITY
# ================================================================

def run_trial(network, sequence, stdp_enabled, homeostasis_enabled):

    W = network["W"]
    Win = network["Win"]
    mask = network["plastic_mask"]
    thresholds = network["thresholds"]

    # Independent neural state for each trial
    v_input = np.zeros(N_INPUT)
    v_core = np.zeros(N_CORE)

    # Synaptic timing traces reset at trial boundaries
    pre_trace = np.zeros(N_CORE)
    post_trace = np.zeros(N_CORE)

    previous_core_spikes = np.zeros(N_CORE)

    total_spikes = np.zeros(N_CORE)

    phase_spikes = np.zeros((2, N_CORE))

    total_potentiation = 0.0
    total_depression = 0.0
    update_events = 0

    input_spike_count = 0

    for t in range(TRIAL_STEPS):

        # --------------------------------------------------------
        # Determine active symbol
        # --------------------------------------------------------

        active_symbol = None
        active_phase = None

        if t < SYMBOL_STEPS:

            active_symbol = sequence[0]
            active_phase = 0

        elif t >= SYMBOL_STEPS + GAP_STEPS:

            active_symbol = sequence[1]
            active_phase = 1

        # --------------------------------------------------------
        # Independent input population
        # --------------------------------------------------------

        input_current = np.zeros(N_INPUT)

        if active_symbol == "A":
            input_current[:4] = INPUT_CURRENT

        elif active_symbol == "B":
            input_current[4:] = INPUT_CURRENT

        v_input += (
            -v_input + input_current
        ) / INPUT_TAU

        input_spikes = (
            v_input >= INPUT_THRESHOLD
        ).astype(float)

        v_input[input_spikes > 0] = 0.0

        input_spike_count += int(input_spikes.sum())

        # --------------------------------------------------------
        # Recurrent core
        # --------------------------------------------------------

        recurrent_current = W @ previous_core_spikes

        external_current = Win @ input_spikes

        core_current = (
            recurrent_current +
            external_current
        )

        v_core += (
            -v_core + core_current
        ) / CORE_TAU

        core_spikes = (
            v_core >= thresholds
        ).astype(float)

        v_core[core_spikes > 0] = 0.0

        total_spikes += core_spikes

        if active_phase is not None:
            phase_spikes[active_phase] += core_spikes

        # --------------------------------------------------------
        # Corrected pair-based STDP
        #
        # W[target, source]
        #
        # Earlier presynaptic spike followed by postsynaptic
        # spike = potentiation.
        #
        # Earlier postsynaptic spike followed by presynaptic
        # spike = depression.
        # --------------------------------------------------------

        if stdp_enabled:

            potentiation_matrix = np.outer(
                core_spikes,
                pre_trace
            )

            depression_matrix = np.outer(
                post_trace,
                core_spikes
            )

            delta = STDP_LR * (
                potentiation_matrix -
                depression_matrix
            )

            # Plasticity restricted to E -> E
            delta[~mask] = 0.0

            positive_delta = np.maximum(delta, 0.0)
            negative_delta = np.minimum(delta, 0.0)

            total_potentiation += float(
                positive_delta.sum()
            )

            total_depression += float(
                -negative_delta.sum()
            )

            update_events += int(
                np.count_nonzero(delta)
            )

            W[mask] += delta[mask]

            W[mask] = np.clip(
                W[mask],
                WEIGHT_MIN,
                WEIGHT_MAX
            )

        # Update timing traces after applying STDP
        pre_trace *= TRACE_DECAY
        post_trace *= TRACE_DECAY

        pre_trace += core_spikes
        post_trace += core_spikes

        previous_core_spikes = core_spikes

    # ------------------------------------------------------------
    # Per-neuron homeostasis
    # ------------------------------------------------------------

    firing_rates = total_spikes / TRIAL_STEPS

    if homeostasis_enabled:

        thresholds += HOMEOSTASIS_RATE * (
            firing_rates - TARGET_RATE
        )

        thresholds[:] = np.clip(
            thresholds,
            THRESHOLD_MIN,
            THRESHOLD_MAX
        )

    return {
        "phase_spikes": phase_spikes,
        "total_spikes": total_spikes,
        "firing_rates": firing_rates,
        "input_spikes": input_spike_count,
        "potentiation": total_potentiation,
        "depression": total_depression,
        "update_events": update_events
    }


# ================================================================
# 3. TRAINING
# ================================================================

def train_network(network, mode, seed):

    rng = np.random.default_rng(seed + 9000)

    settings = MODES[mode]

    training_order = (
        TRAIN_SEQUENCES *
        (TRAINING_TRIALS // len(TRAIN_SEQUENCES))
    )

    rng.shuffle(training_order)

    total_spikes = 0
    total_input_spikes = 0
    total_potentiation = 0.0
    total_depression = 0.0
    total_updates = 0

    for index, sequence in enumerate(training_order):

        result = run_trial(
            network,
            sequence,
            settings["stdp"],
            settings["homeostasis"]
        )

        total_spikes += int(
            result["total_spikes"].sum()
        )

        total_input_spikes += result["input_spikes"]

        total_potentiation += result["potentiation"]
        total_depression += result["depression"]
        total_updates += result["update_events"]

        if (index + 1) % 40 == 0:

            print(
                f"  Trial {index + 1:3d}/{TRAINING_TRIALS} | "
                f"Core spikes: {total_spikes} | "
                f"STDP events: {total_updates}"
            )

    return {
        "training_spikes": total_spikes,
        "input_spikes": total_input_spikes,
        "potentiation": total_potentiation,
        "depression": total_depression,
        "update_events": total_updates
    }


# ================================================================
# 4. TESTING WITHOUT LEARNING
# ================================================================

def evaluate(network):

    results = {}

    for sequence in TEST_SEQUENCES:

        all_phase_spikes = []
        all_total_spikes = []
        all_rates = []

        for _ in range(TEST_TRIALS):

            result = run_trial(
                network,
                sequence,
                stdp_enabled=False,
                homeostasis_enabled=False
            )

            all_phase_spikes.append(
                result["phase_spikes"]
            )

            all_total_spikes.append(
                result["total_spikes"]
            )

            all_rates.append(
                result["firing_rates"]
            )

        results[sequence] = {
            "phase_spikes": np.array(all_phase_spikes),
            "total_spikes": np.array(all_total_spikes),
            "rates": np.array(all_rates)
        }

    return results


# ================================================================
# 5. CONTEXT-DEPENDENT RESPONSE
# ================================================================

def normalized_distance(a, b):

    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)

    denominator = (
        np.linalg.norm(a) +
        np.linalg.norm(b) +
        1e-9
    )

    return float(
        np.linalg.norm(a - b) / denominator
    )


def context_scores(results):

    # Compare the SAME second symbol after different histories.
    #
    # AB vs BB:
    # The second symbol is B in both cases.
    # Only the first symbol differs.
    #
    # BA vs AA:
    # The second symbol is A in both cases.
    # Only the first symbol differs.

    AB_second = results[("A", "B")][
        "phase_spikes"
    ][:, 1, :].mean(axis=0)

    BB_second = results[("B", "B")][
        "phase_spikes"
    ][:, 1, :].mean(axis=0)

    BA_second = results[("B", "A")][
        "phase_spikes"
    ][:, 1, :].mean(axis=0)

    AA_second = results[("A", "A")][
        "phase_spikes"
    ][:, 1, :].mean(axis=0)

    return {
        "B_after_A_vs_B": normalized_distance(
            AB_second,
            BB_second
        ),
        "A_after_B_vs_A": normalized_distance(
            BA_second,
            AA_second
        )
    }


# ================================================================
# 6. NETWORK AUDIT
# ================================================================

def audit_network(initial, final, results):

    initial_W = initial["W"]
    final_W = final["W"]

    changed_mask = (
        np.abs(final_W - initial_W) > 1e-10
    )

    plastic_mask = initial["plastic_mask"]

    plastic_changed = (
        changed_mask & plastic_mask
    )

    plastic_weights = final_W[plastic_mask]

    all_rates = np.concatenate([
        results[s]["rates"]
        for s in TEST_SEQUENCES
    ], axis=0)

    all_spikes = np.concatenate([
        results[s]["total_spikes"]
        for s in TEST_SEQUENCES
    ], axis=0)

    return {
        "connections_initial": int(
            np.count_nonzero(initial_W)
        ),

        "plastic_connections": int(
            np.count_nonzero(plastic_mask)
        ),

        "changed_all_connections": int(
            np.count_nonzero(changed_mask)
        ),

        "changed_plastic_connections": int(
            np.count_nonzero(plastic_changed)
        ),

        "mean_plastic_weight": float(
            np.mean(plastic_weights)
        ) if len(plastic_weights) else 0.0,

        "min_threshold": float(
            np.min(final["thresholds"])
        ),

        "max_threshold": float(
            np.max(final["thresholds"])
        ),

        "mean_firing_rate": float(
            np.mean(all_rates)
        ),

        "silent_neuron_fraction": float(
            np.mean(all_rates == 0)
        ),

        "active_neuron_fraction": float(
            np.mean(all_rates > 0)
        ),

        "mean_spikes_per_trial": float(
            np.mean(np.sum(all_spikes, axis=1))
        ),

        "excitatory_mean_rate": float(
            np.mean(all_rates[:, :N_E])
        ),

        "inhibitory_mean_rate": float(
            np.mean(all_rates[:, N_E:])
        )
    }


# ================================================================
# 7. MAIN EXPERIMENT
# ================================================================

all_reports = []

for seed in SEEDS:

    print("\n" + "=" * 68)
    print("RANDOM SEED:", seed)
    print("=" * 68)

    base_network = create_network(seed)

    # Identical starting parameters for all four modes
    initial_networks = {
        mode: deepcopy(base_network)
        for mode in MODES
    }

    # Baseline
    print("\nBASELINE — BEFORE TRAINING")

    baseline_results = evaluate(
        deepcopy(base_network)
    )

    baseline_scores = context_scores(
        baseline_results
    )

    print(
        "B after A vs B:",
        round(baseline_scores["B_after_A_vs_B"], 5)
    )

    print(
        "A after B vs A:",
        round(baseline_scores["A_after_B_vs_A"], 5)
    )

    # Four controlled modes
    seed_reports = {}

    for mode in ["A", "B", "C", "D"]:

        settings = MODES[mode]

        print("\n" + "-" * 68)
        print(
            f"MODE {mode} | "
            f"STDP={settings['stdp']} | "
            f"HOMEOSTASIS={settings['homeostasis']}"
        )
        print("-" * 68)

        network = initial_networks[mode]

        training_report = train_network(
            network,
            mode,
            seed
        )

        test_results = evaluate(network)

        scores = context_scores(test_results)

        audit = audit_network(
            base_network,
            network,
            test_results
        )

        print("\nCONTEXT SCORES")

        for key, value in scores.items():
            print(f"{key:25s}: {value:.5f}")

        print("\nTRAINING AUDIT")

        for key, value in training_report.items():
            print(f"{key:30s}: {value}")

        print("\nNETWORK AUDIT")

        for key, value in audit.items():
            print(f"{key:30s}: {value}")

        seed_reports[mode] = {
            "training": training_report,
            "scores": scores,
            "audit": audit
        }

    all_reports.append({
        "seed": seed,
        "baseline": baseline_scores,
        "modes": seed_reports
    })


# ================================================================
# 8. FINAL COMPARISON
# ================================================================

print("\n" + "=" * 68)
print("FINAL MULTI-SEED COMPARISON")
print("=" * 68)

score_names = [
    "B_after_A_vs_B",
    "A_after_B_vs_A"
]

for score_name in score_names:

    print("\n", score_name)

    for mode in ["A", "B", "C", "D"]:

        values = np.array([
            report["modes"][mode]["scores"][score_name]
            for report in all_reports
        ])

        print(
            f"Mode {mode}: "
            f"{values.mean():.5f} +/- {values.std():.5f}"
        )


# Compare STDP effect while keeping homeostasis identical
print("\n" + "=" * 68)
print("STDP EFFECT — CONTROLLED COMPARISON")
print("=" * 68)

for score_name in score_names:

    print("\n", score_name)

    for seed_report in all_reports:

        modes = seed_report["modes"]

        effect_without_homeostasis = (
            modes["C"]["scores"][score_name] -
            modes["A"]["scores"][score_name]
        )

        effect_with_homeostasis = (
            modes["D"]["scores"][score_name] -
            modes["B"]["scores"][score_name]
        )

        print(
            f"Seed {seed_report['seed']} | "
            f"STDP effect, H OFF: "
            f"{effect_without_homeostasis:+.5f} | "
            f"STDP effect, H ON: "
            f"{effect_with_homeostasis:+.5f}"
        )


# ================================================================
# 9. FINAL STABILITY AND LEARNING REPORT
# ================================================================

print("\n" + "=" * 68)
print("FINAL VALIDATION")
print("=" * 68)

for mode in ["A", "B", "C", "D"]:

    changed = np.array([
        report["modes"][mode]["audit"][
            "changed_plastic_connections"
        ]
        for report in all_reports
    ])

    firing = np.array([
        report["modes"][mode]["audit"][
            "mean_firing_rate"
        ]
        for report in all_reports
    ])

    silent = np.array([
        report["modes"][mode]["audit"][
            "silent_neuron_fraction"
        ]
        for report in all_reports
    ])

    print(f"\nMODE {mode}")

    print("Changed plastic synapses:", changed.tolist())
    print("Mean firing rate:", round(float(firing.mean()), 5))
    print("Silent fraction:", round(float(silent.mean()), 5))

    if mode in ["C", "D"]:

        update_events = [
            report["modes"][mode]["training"]["update_events"]
            for report in all_reports
        ]

        potentiation = [
            report["modes"][mode]["training"]["potentiation"]
            for report in all_reports
        ]

        depression = [
            report["modes"][mode]["training"]["depression"]
            for report in all_reports
        ]

        print("STDP update events:", update_events)
        print("Potentiation:", np.round(potentiation, 5))
        print("Depression:", np.round(depression, 5))


# Final automated warning
print("\n" + "=" * 68)
print("EXPERIMENT DIAGNOSTIC")
print("=" * 68)

mode_d_changes = [
    report["modes"]["D"]["audit"][
        "changed_plastic_connections"
    ]
    for report in all_reports
]

mode_d_silence = np.mean([
    report["modes"]["D"]["audit"][
        "silent_neuron_fraction"
    ]
    for report in all_reports
])

if all(value == 0 for value in mode_d_changes):

    print("WARNING: No lasting plastic synaptic changes detected.")

else:

    print("Plastic synaptic changes detected.")

if mode_d_silence > 0.80:

    print("WARNING: Network remains excessively silent.")

elif mode_d_silence > 0.50:

    print("WARNING: Many neurons remain inactive.")

else:

    print("Network activity passed the basic participation check.")

print(
    "\nRuntime:",
    round(time.time() - START_TIME, 2),
    "seconds"
)

print("\nEXPERIMENT 002R FINISHED")
print("=" * 68)
