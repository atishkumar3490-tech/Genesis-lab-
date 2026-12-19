
# ==========================================
# SYNAPSE OS
# EXPERIMENT 003
# SPIKE-TIMING-DEPENDENT PLASTICITY
# ==========================================

import matplotlib.pyplot as plt
import math

# Learning parameters
A_plus = 0.05
A_minus = 0.05

tau_plus = 20.0
tau_minus = 20.0

initial_weight = 0.5

# Weight boundaries
minimum_weight = 0.0
maximum_weight = 1.0


def stdp_update(pre_spike, post_spike, weight):

    delta_t = post_spike - pre_spike

    if delta_t > 0:

        change = A_plus * math.exp(
            -delta_t / tau_plus
        )

    elif delta_t < 0:

        change = -A_minus * math.exp(
            delta_t / tau_minus
        )

    else:
        change = 0.0

    weight += change

    weight = max(
        minimum_weight,
        min(maximum_weight, weight)
    )

    return weight, change


# ==========================================
# TEST 1: PRE SPIKES BEFORE POST
# ==========================================

weight_1 = initial_weight

pre_spikes_1 = [10, 30, 50, 70]
post_spikes_1 = [15, 35, 55, 75]

history_1 = [weight_1]

print("TEST 1: PRE BEFORE POST")

for pre, post in zip(pre_spikes_1, post_spikes_1):

    weight_1, change = stdp_update(
        pre,
        post,
        weight_1
    )

    history_1.append(weight_1)

    print(
        "Pre:", pre,
        "Post:", post,
        "Weight:", round(weight_1, 4),
        "Change:", round(change, 4)
    )


# ==========================================
# TEST 2: POST SPIKES BEFORE PRE
# ==========================================

weight_2 = initial_weight

pre_spikes_2 = [15, 35, 55, 75]
post_spikes_2 = [10, 30, 50, 70]

history_2 = [weight_2]

print("\nTEST 2: POST BEFORE PRE")

for pre, post in zip(pre_spikes_2, post_spikes_2):

    weight_2, change = stdp_update(
        pre,
        post,
        weight_2
    )

    history_2.append(weight_2)

    print(
        "Pre:", pre,
        "Post:", post,
        "Weight:", round(weight_2, 4),
        "Change:", round(change, 4)
    )


# ==========================================
# VISUALIZE LEARNING
# ==========================================

plt.figure(figsize=(11, 6))

plt.plot(
    history_1,
    marker="o",
    label="Pre before Post"
)

plt.plot(
    history_2,
    marker="s",
    label="Post before Pre"
)

plt.xlabel("Learning Events")
plt.ylabel("Synaptic Weight")

plt.title("SYNAPSE OS - STDP Learning Experiment")

plt.ylim(0, 1)
plt.legend()
plt.grid()

plt.show()


# ==========================================
# FINAL RESULTS
# ==========================================

print("\nFINAL SYNAPSE RESULTS")

print("Initial Weight:", initial_weight)

print("Test 1 Final Weight:", round(weight_1, 4))

print("Test 2 Final Weight:", round(weight_2, 4))
