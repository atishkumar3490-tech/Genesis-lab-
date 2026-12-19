
# ==================================================
# SYNAPSE OS
# EXPERIMENT 004
# STDP-INTEGRATED MULTI-NEURON NETWORK
# ==================================================

import matplotlib.pyplot as plt
import math

# Simulation configuration
TOTAL_TIME = 150
DT = 1.0
TAU = 20.0

THRESHOLD = 1.0
RESET_VOLTAGE = 0.0

# Network configuration
NEURON_NAMES = ["A", "B", "C"]

INITIAL_WEIGHTS = {
    ("A", "B"): 0.5,
    ("B", "C"): 0.5
}

# Synaptic signal duration
SYNAPSE_DURATION = 25

# STDP learning parameters
A_PLUS = 0.01
A_MINUS = 0.01

TAU_PLUS = 20.0
TAU_MINUS = 20.0

MIN_WEIGHT = 0.05
MAX_WEIGHT = 1.5


# ==================================================
# NEURAL NETWORK SIMULATION
# ==================================================

def simulate_network(weights):

    voltages = {
        name: 0.0 for name in NEURON_NAMES
    }

    spike_times = {
        name: [] for name in NEURON_NAMES
    }

    voltage_history = {
        name: [] for name in NEURON_NAMES
    }

    for t in range(TOTAL_TIME):

        # External input
        input_current = {
            "A": 1.5 if 10 <= t < 80 else 0.0,
            "B": 0.0,
            "C": 0.0
        }

        # Synaptic input A -> B
        recent_A_spikes = [
            spike for spike in spike_times["A"]
            if 0 <= t - spike < SYNAPSE_DURATION
        ]

        if recent_A_spikes:
            input_current["B"] += (
                1.5 * weights[("A", "B")] / 0.5
            )

        # Synaptic input B -> C
        recent_B_spikes = [
            spike for spike in spike_times["B"]
            if 0 <= t - spike < SYNAPSE_DURATION
        ]

        if recent_B_spikes:
            input_current["C"] += (
                1.5 * weights[("B", "C")] / 0.5
            )

        # Update neurons in sequence
        for name in NEURON_NAMES:

            voltage = voltages[name]

            voltage += (DT / TAU) * (
                -voltage + input_current[name]
            )

            if voltage >= THRESHOLD:

                spike_times[name].append(t)
                voltage = RESET_VOLTAGE

            voltages[name] = voltage

            voltage_history[name].append(voltage)

    return spike_times, voltage_history


# ==================================================
# STDP LEARNING
# ==================================================

def apply_stdp(pre_spikes, post_spikes, initial_weight):

    weight = initial_weight
    changes = []

    # Pair corresponding spike events
    for pre, post in zip(pre_spikes, post_spikes):

        delta_t = post - pre

        if delta_t > 0:

            change = A_PLUS * math.exp(
                -delta_t / TAU_PLUS
            )

        elif delta_t < 0:

            change = -A_MINUS * math.exp(
                delta_t / TAU_MINUS
            )

        else:
            change = 0.0

        weight += change

        weight = max(
            MIN_WEIGHT,
            min(MAX_WEIGHT, weight)
        )

        changes.append(change)

    return weight, changes


# ==================================================
# PHASE 1: INITIAL NETWORK
# ==================================================

print("PHASE 1: INITIAL NETWORK")

initial_spikes, initial_history = simulate_network(
    INITIAL_WEIGHTS.copy()
)

for name in NEURON_NAMES:

    print(
        f"Neuron {name}:",
        len(initial_spikes[name]),
        "spikes",
        initial_spikes[name]
    )


# ==================================================
# PHASE 2: APPLY STDP
# ==================================================

learned_weights = INITIAL_WEIGHTS.copy()

learned_weights[("A", "B")], changes_ab = apply_stdp(
    initial_spikes["A"],
    initial_spikes["B"],
    INITIAL_WEIGHTS[("A", "B")]
)

learned_weights[("B", "C")], changes_bc = apply_stdp(
    initial_spikes["B"],
    initial_spikes["C"],
    INITIAL_WEIGHTS[("B", "C")]
)


print("\nPHASE 2: SYNAPTIC LEARNING")

for connection in INITIAL_WEIGHTS:

    print(
        connection,
        "Initial:",
        round(INITIAL_WEIGHTS[connection], 4),
        "Learned:",
        round(learned_weights[connection], 4)
    )


# ==================================================
# PHASE 3: RUN NETWORK AGAIN
# ==================================================

print("\nPHASE 3: NETWORK AFTER LEARNING")

final_spikes, final_history = simulate_network(
    learned_weights
)

for name in NEURON_NAMES:

    print(
        f"Neuron {name}:",
        len(final_spikes[name]),
        "spikes",
        final_spikes[name]
    )


# ==================================================
# PHASE 4: VISUALIZE NETWORK
# ==================================================

fig, axes = plt.subplots(2, 1, figsize=(13, 9))

# Initial network
for name in NEURON_NAMES:

    axes[0].plot(
        initial_history[name],
        label=f"Neuron {name}"
    )

axes[0].set_title("Network Before STDP")
axes[0].set_ylabel("Voltage")
axes[0].legend()
axes[0].grid()

# Network after learning
for name in NEURON_NAMES:

    axes[1].plot(
        final_history[name],
        label=f"Neuron {name}"
    )

axes[1].set_title("Network After STDP")
axes[1].set_xlabel("Time (ms)")
axes[1].set_ylabel("Voltage")
axes[1].legend()
axes[1].grid()

plt.tight_layout()
plt.show()


# ==================================================
# FINAL EXPERIMENT REPORT
# ==================================================

print("\n================================")
print("SYNAPSE EXPERIMENT 004 REPORT")
print("================================")

print("Initial weights:", INITIAL_WEIGHTS)
print("Learned weights:", learned_weights)

print("A -> B weight change:",
      round(
          learned_weights[("A", "B")]
          - INITIAL_WEIGHTS[("A", "B")], 5
      ))

print("B -> C weight change:",
      round(
          learned_weights[("B", "C")]
          - INITIAL_WEIGHTS[("B", "C")], 5
      ))

print("\nExperiment completed.")
