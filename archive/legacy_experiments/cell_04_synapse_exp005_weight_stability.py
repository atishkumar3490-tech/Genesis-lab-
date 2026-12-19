
# ==================================================
# SYNAPSE OS
# EXPERIMENT 005
# SYNAPTIC STABILITY AND WEIGHT REGULATION
# ==================================================

import matplotlib.pyplot as plt
import math

# STDP configuration
A_PLUS = 0.05
TAU_PLUS = 20.0

INITIAL_WEIGHT = 0.5
MAX_WEIGHT = 1.0
MIN_WEIGHT = 0.0

LEARNING_EVENTS = 30

# Spike timing difference
DELTA_T = 5


# ==================================================
# LEARNING SIMULATION
# ==================================================

unbounded_weight = INITIAL_WEIGHT
bounded_weight = INITIAL_WEIGHT

unbounded_history = [unbounded_weight]
bounded_history = [bounded_weight]

print("SYNAPTIC STABILITY EXPERIMENT")

for event in range(LEARNING_EVENTS):

    # STDP potentiation
    change = A_PLUS * math.exp(
        -DELTA_T / TAU_PLUS
    )

    # Without weight regulation
    unbounded_weight += change

    # With weight regulation
    bounded_weight += change

    bounded_weight = max(
        MIN_WEIGHT,
        min(MAX_WEIGHT, bounded_weight)
    )

    unbounded_history.append(unbounded_weight)
    bounded_history.append(bounded_weight)

    print(
        f"Event {event + 1:02d} | "
        f"Unbounded: {unbounded_weight:.4f} | "
        f"Bounded: {bounded_weight:.4f}"
    )


# ==================================================
# VISUALIZE BOTH SYSTEMS
# ==================================================

plt.figure(figsize=(12, 6))

plt.plot(
    unbounded_history,
    marker="o",
    label="Without Weight Regulation"
)

plt.plot(
    bounded_history,
    marker="s",
    label="With Weight Regulation"
)

plt.axhline(
    MAX_WEIGHT,
    linestyle="--",
    label="Maximum Weight"
)

plt.xlabel("Learning Events")
plt.ylabel("Synaptic Weight")

plt.title("SYNAPSE OS - Synaptic Stability")

plt.legend()
plt.grid()
plt.show()


# ==================================================
# FINAL REPORT
# ==================================================

print("\nFINAL RESULTS")

print(
    "Initial Weight:",
    INITIAL_WEIGHT
)

print(
    "Unbounded Final Weight:",
    round(unbounded_weight, 4)
)

print(
    "Bounded Final Weight:",
    round(bounded_weight, 4)
)

print("\nExperiment completed.")
