
import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# SYNAPSE OS — EXPERIMENT 006
# ADAPTIVE NEURAL EXPANSION (ANE)
# ============================================================

np.random.seed(42)

# ---------------- EXPERIMENT SETTINGS ----------------

TOTAL_EVENTS = 100

INITIAL_WEIGHT = 0.50
MAX_WEIGHT = 1.00
MIN_WEIGHT = 0.00

LEARNING_RATE = 0.035

SATURATION_LIMIT = 5
DEMAND_THRESHOLD = 0.15

RESERVE_WEIGHT = 0.0
EXPANSION_WEIGHT = 0.35

# ---------------- NETWORK CLASS ----------------

class NeuralNetwork:

    def __init__(self, adaptive=False):

        self.adaptive = adaptive

        self.weight = INITIAL_WEIGHT
        self.reserve_weight = RESERVE_WEIGHT

        self.reserve_active = False

        self.saturation_count = 0

        self.main_spikes = []
        self.reserve_spikes = []

        self.performance = []
        self.weights = []

        self.expansion_event = None

    def process_event(self, event, demand):

        # External signal strength
        input_signal = 0.80

        # Main neuron receives synaptic input
        main_input = input_signal * self.weight

        # Main neuron output
        main_output = min(main_input, 1.0)

        # How much demand remains unsatisfied?
        unmet_demand = max(0.0, demand - main_output)

        reserve_output = 0.0

        # Reserve neuron is available only in adaptive network
        if self.adaptive and self.reserve_active:

            reserve_input = (
                input_signal * self.reserve_weight
            )

            reserve_output = min(reserve_input, 1.0)

        # Combined output, capped at 1
        total_output = min(
            main_output + reserve_output,
            1.0
        )

        # Record activity
        self.main_spikes.append(
            1 if main_output >= 0.60 else 0
        )

        self.reserve_spikes.append(
            1 if reserve_output >= 0.20 else 0
        )

        # Performance score
        error = abs(demand - total_output)

        score = max(0.0, 1.0 - error)

        self.performance.append(score)

        self.weights.append(self.weight)

        # ---------------- LEARNING ----------------

        # Simplified positive learning signal
        if demand > main_output:

            self.weight += LEARNING_RATE

        # Bound the original connection
        self.weight = np.clip(
            self.weight,
            MIN_WEIGHT,
            MAX_WEIGHT
        )

        # ---------------- SATURATION MONITOR ----------------

        if self.weight >= MAX_WEIGHT:

            self.saturation_count += 1

        else:

            self.saturation_count = 0

        # ---------------- ADAPTIVE EXPANSION ----------------

        if (
            self.adaptive
            and not self.reserve_active
            and self.saturation_count >= SATURATION_LIMIT
            and unmet_demand >= DEMAND_THRESHOLD
        ):

            self.reserve_active = True

            self.reserve_weight = EXPANSION_WEIGHT

            self.expansion_event = event

            print(
                f"\n[EXPANSION] Reserve neuron activated "
                f"at event {event}"
            )

# ---------------- CREATE NETWORKS ----------------

fixed_network = NeuralNetwork(adaptive=False)

adaptive_network = NeuralNetwork(adaptive=True)

# ---------------- RUN BOTH NETWORKS ----------------

for event in range(TOTAL_EVENTS):

    # Demand gradually increases
    demand = min(
        0.45 + (event * 0.006),
        0.98
    )

    fixed_network.process_event(event, demand)

    adaptive_network.process_event(event, demand)

# ---------------- RESULTS ----------------

def show_results(name, network):

    avg_performance = np.mean(network.performance)

    active_neurons = (
        2 if network.reserve_active else 1
    )

    print("\n" + "=" * 45)
    print(name)
    print("=" * 45)

    print(
        "Average Performance:",
        round(avg_performance, 4)
    )

    print(
        "Final Main Weight:",
        round(network.weight, 4)
    )

    print(
        "Reserve Neuron Active:",
        network.reserve_active
    )

    print(
        "Active Neuron Count:",
        active_neurons
    )

    print(
        "Total Main Spikes:",
        sum(network.main_spikes)
    )

    print(
        "Total Reserve Spikes:",
        sum(network.reserve_spikes)
    )

    print(
        "Expansion Event:",
        network.expansion_event
    )

show_results("FIXED NETWORK", fixed_network)

show_results("ADAPTIVE NETWORK", adaptive_network)

# ---------------- PERFORMANCE COMPARISON ----------------

fixed_score = np.mean(fixed_network.performance)

adaptive_score = np.mean(adaptive_network.performance)

print("\n" + "=" * 45)
print("FINAL COMPARISON")
print("=" * 45)

print("Fixed Performance:", round(fixed_score, 4))

print("Adaptive Performance:", round(adaptive_score, 4))

print(
    "Performance Difference:",
    round(adaptive_score - fixed_score, 4)
)

if adaptive_score > fixed_score:

    print("Result: Adaptive network performed better.")

elif adaptive_score < fixed_score:

    print("Result: Fixed network performed better.")

else:

    print("Result: Both networks performed equally.")

# ---------------- VISUALIZATION ----------------

fig, axes = plt.subplots(3, 1, figsize=(11, 12))

# 1. Synaptic weights
axes[0].plot(
    fixed_network.weights,
    label="Fixed Network"
)

axes[0].plot(
    adaptive_network.weights,
    label="Adaptive Network"
)

axes[0].axhline(
    MAX_WEIGHT,
    linestyle="--",
    label="Maximum Weight"
)

axes[0].set_title("Synaptic Weight Stability")

axes[0].set_xlabel("Event")

axes[0].set_ylabel("Weight")

axes[0].legend()

axes[0].grid(True)

# 2. Performance
axes[1].plot(
    fixed_network.performance,
    label="Fixed Network"
)

axes[1].plot(
    adaptive_network.performance,
    label="Adaptive Network"
)

axes[1].set_title("Network Performance")

axes[1].set_xlabel("Event")

axes[1].set_ylabel("Performance Score")

axes[1].legend()

axes[1].grid(True)

# 3. Reserve neuron activity
axes[2].plot(
    adaptive_network.reserve_spikes,
    label="Reserve Neuron Activity"
)

axes[2].set_title("Adaptive Reserve Neuron Activity")

axes[2].set_xlabel("Event")

axes[2].set_ylabel("Activity")

axes[2].legend()

axes[2].grid(True)

plt.tight_layout()

plt.show()

print("\nEXPERIMENT 006 COMPLETED.")
