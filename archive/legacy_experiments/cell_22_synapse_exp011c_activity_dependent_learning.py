
import math

print("=" * 65)
print("SYNAPSE OS - EXPERIMENT 011C")
print("ACTIVITY-DEPENDENT SYNAPTIC LEARNING")
print("=" * 65)

# ==========================================
# PHASE 1: STDP CONFIGURATION
# ==========================================

INITIAL_WEIGHT = 3.0
MIN_WEIGHT = 0.0
MAX_WEIGHT = 10.0

A_PLUS = 0.12
A_MINUS = 0.12
TAU_PLUS = 20.0
TAU_MINUS = 20.0

PAIRING_DELAY = 7.0
TRAINING_PAIRS = 40

weight_ab = INITIAL_WEIGHT
weight_bc = INITIAL_WEIGHT

history_ab = []
history_bc = []

# ==========================================
# PHASE 2: ACTIVITY-DEPENDENT STDP
# ==========================================

def stdp_update(weight, pre_time, post_time):
    delta_t = post_time - pre_time

    if delta_t > 0:
        change = A_PLUS * math.exp(-delta_t / TAU_PLUS)
    elif delta_t < 0:
        change = -A_MINUS * math.exp(delta_t / TAU_MINUS)
    else:
        change = 0.0

    return max(MIN_WEIGHT, min(MAX_WEIGHT, weight + change))

print("\nPHASE 1: LEARNING")

for i in range(TRAINING_PAIRS):

    # Repeated correlated activity.
    # A precedes B; B precedes C.

    base_time = i * 100.0

    a_spike = base_time + 10.0
    b_spike = base_time + 17.0
    c_spike = base_time + 24.0

    # Local STDP updates
    weight_ab = stdp_update(
        weight_ab, a_spike, b_spike
    )

    weight_bc = stdp_update(
        weight_bc, b_spike, c_spike
    )

    history_ab.append(weight_ab)
    history_bc.append(weight_bc)

print("Initial A->B weight:", INITIAL_WEIGHT)
print("Initial B->C weight:", INITIAL_WEIGHT)

print("Final A->B weight:", round(weight_ab, 4))
print("Final B->C weight:", round(weight_bc, 4))

print("Training pairings:", TRAINING_PAIRS)

# ==========================================
# PHASE 3: FREEZE LEARNED WEIGHTS
# ==========================================

learned_ab = weight_ab
learned_bc = weight_bc

print("\nPHASE 2: WEIGHTS FROZEN")
print("A->B:", round(learned_ab, 4))
print("B->C:", round(learned_bc, 4))

# ==========================================
# PHASE 4: CONNECTED LIF NETWORK
# ==========================================

TAU_M = 20.0
TAU_SYN = 5.0
THRESHOLD = 1.0
RESET = 0.0

DT = 1.0
TOTAL_TIME = 160

DECAY = math.exp(-DT / TAU_SYN)
MEMBRANE_DECAY = math.exp(-DT / TAU_M)


def run_network(w_ab, w_bc):

    v_a = 0.0
    v_b = 0.0
    v_c = 0.0

    syn_b = 0.0
    syn_c = 0.0

    spikes_a = []
    spikes_b = []
    spikes_c = []

    for step in range(TOTAL_TIME):

        t = step * DT

        # Decay existing synaptic currents
        syn_b *= DECAY
        syn_c *= DECAY

        # External input only to A
        current_a = 1.5 if 10 <= t < 60 else 0.0

        # LIF updates
        v_a = current_a + (
            v_a - current_a
        ) * MEMBRANE_DECAY

        v_b = syn_b + (
            v_b - syn_b
        ) * MEMBRANE_DECAY

        v_c = syn_c + (
            v_c - syn_c
        ) * MEMBRANE_DECAY

        fired_a = v_a >= THRESHOLD
        fired_b = v_b >= THRESHOLD
        fired_c = v_c >= THRESHOLD

        # Record and reset
        if fired_a:
            spikes_a.append(t)
            v_a = RESET

        if fired_b:
            spikes_b.append(t)
            v_b = RESET

        if fired_c:
            spikes_c.append(t)
            v_c = RESET

        # Deliver signals for the next timestep
        if fired_a:
            syn_b += w_ab

        if fired_b:
            syn_c += w_bc

    return spikes_a, spikes_b, spikes_c


# ==========================================
# PHASE 5: BEFORE VS AFTER LEARNING
# ==========================================

print("\nPHASE 3: FIXED INITIAL NETWORK")

before = run_network(
    INITIAL_WEIGHT,
    INITIAL_WEIGHT
)

print("A:", before[0])
print("B:", before[1])
print("C:", before[2])

print("\nPHASE 4: LEARNED NETWORK")

after = run_network(
    learned_ab,
    learned_bc
)

print("A:", after[0])
print("B:", after[1])
print("C:", after[2])

# ==========================================
# PHASE 6: VALIDATION
# ==========================================

before_full = (
    len(before[0]) > 0
    and len(before[1]) > 0
    and len(before[2]) > 0
)

after_full = (
    len(after[0]) > 0
    and len(after[1]) > 0
    and len(after[2]) > 0
)

weights_changed = (
    learned_ab > INITIAL_WEIGHT
    and learned_bc > INITIAL_WEIGHT
)

print("\nPHASE 5: VALIDATION")

print("Weights changed:", weights_changed)
print("Initial full propagation:", before_full)
print("Learned full propagation:", after_full)

if after[0] and after[1]:
    print(
        "A->B first delay:",
        after[1][0] - after[0][0]
    )

if after[1] and after[2]:
    print(
        "B->C first delay:",
        after[2][0] - after[1][0]
    )

if weights_changed and not before_full and after_full:
    print("\nEXPERIMENT 011C: PASS")
    print("Activity-dependent adaptation improved propagation.")

elif weights_changed and after_full:
    print("\nEXPERIMENT 011C: PARTIAL PASS")
    print("Weights adapted and learned network propagated.")

elif weights_changed:
    print("\nEXPERIMENT 011C: LEARNING PASS, PROPAGATION FAIL")
    print("Weights changed, but full propagation was not achieved.")

else:
    print("\nEXPERIMENT 011C: FAIL")
    print("No effective weight adaptation detected.")

print("\nIMPORTANT:")
print("STDP rule was predefined.")
print("Training activity was externally specified.")
print("No autonomous learning-rule evolution.")
print("No structural growth or neuron creation.")
print("=" * 65)
