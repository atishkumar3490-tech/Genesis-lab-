import numpy as np
import math

# ==========================================
# EXPERIMENT 010C-A2
# CORRECTED LIF CALIBRATION & RECOGNITION
# ==========================================

TAU = 10.0
THRESHOLD = 1.0
DT = 1.0
STEPS = 200

RADIUS = 0.75
MAX_CURRENT_GAIN = 2.0

def lif_spike_count(current):
    voltage = 0.0
    spikes = 0

    # Exact discrete-time LIF update
    decay = math.exp(-DT / TAU)

    for _ in range(STEPS):
        voltage = current + (voltage - current) * decay

        if voltage >= THRESHOLD:
            spikes += 1
            voltage = 0.0

    return spikes


def similarity_from_distance(distance):
    if distance >= RADIUS:
        return 0.0

    return 1.0 - (distance / RADIUS)


def distance_to_current(distance):
    similarity = similarity_from_distance(distance)

    # Corrected mapping:
    # current > threshold inside radius
    # current = threshold at/outside radius
    return THRESHOLD + MAX_CURRENT_GAIN * similarity


def recognize_distance(distance):
    current = distance_to_current(distance)
    return lif_spike_count(current)


# ==========================================
# PHASE 1: BASIC LIF VALIDATION
# ==========================================

print("=" * 50)
print("PHASE 1: LIF VALIDATION")
print("=" * 50)

for current in [0.5, 0.8, 0.95, 1.0, 1.001, 1.05, 1.2, 1.5, 2.0, 3.0]:
    spikes = lif_spike_count(current)
    print(f"Current: {current:.3f} | Spikes: {spikes}")

assert lif_spike_count(1.0) == 0
assert lif_spike_count(1.2) > 0
assert lif_spike_count(2.0) > lif_spike_count(1.2)

print("\nBasic LIF checks: PASSED")


# ==========================================
# PHASE 2: RADIUS CALIBRATION
# ==========================================

print("\n" + "=" * 50)
print("PHASE 2: RADIUS CALIBRATION")
print("=" * 50)

distances_to_test = [
    0.0,
    0.1,
    0.2,
    0.5,
    0.7,
    0.749,
    0.75,
    0.751,
    0.8
]

for distance in distances_to_test:
    current = distance_to_current(distance)
    spikes = recognize_distance(distance)

    print(
        f"Distance: {distance:.3f} | "
        f"Current: {current:.4f} | "
        f"Spikes: {spikes}"
    )

assert recognize_distance(0.0) > 0
assert recognize_distance(0.5) > 0
assert recognize_distance(0.75) == 0
assert recognize_distance(0.8) == 0

print("\nRadius boundary checks: PASSED")


# ==========================================
# PHASE 3: MEASURE EFFECTIVE RADIUS
# ==========================================

print("\n" + "=" * 50)
print("PHASE 3: EFFECTIVE RADIUS")
print("=" * 50)

distance_grid = np.linspace(0.0, 1.0, 10001)

recognized_distances = [
    distance
    for distance in distance_grid
    if recognize_distance(distance) > 0
]

effective_radius = max(recognized_distances)

print(f"Configured radius: {RADIUS:.4f}")
print(f"Measured radius:   {effective_radius:.4f}")
print(f"Radius difference: {abs(RADIUS-effective_radius):.4f}")

assert effective_radius <= RADIUS
assert RADIUS - effective_radius <= 0.001

print("Effective radius check: PASSED")


# ==========================================
# PHASE 4: EIGHT-CLASS RECOGNITION
# ==========================================

print("\n" + "=" * 50)
print("PHASE 4: RECOGNITION TEST")
print("=" * 50)

centres = np.array([
    [-4.0,  0.0],
    [-3.0,  3.0],
    [ 0.0,  4.0],
    [ 3.0,  3.0],
    [ 4.0,  0.0],
    [ 3.0, -3.0],
    [ 0.0, -4.0],
    [-3.0, -3.0]
])

rng = np.random.default_rng(42)

correct = 0
incorrect = 0
unrecognized = 0
total = 0

for true_class, centre in enumerate(centres):

    for _ in range(20):
        sample = centre + rng.normal(0, 0.15, size=2)

        spike_scores = []

        for prototype in centres:
            distance = np.linalg.norm(sample - prototype)
            current = distance_to_current(distance)
            score = lif_spike_count(current)

            spike_scores.append(score)

        best_score = max(spike_scores)

        if best_score == 0:
            predicted_class = None
            unrecognized += 1
        else:
            predicted_class = int(np.argmax(spike_scores))

        if predicted_class == true_class:
            correct += 1
        elif predicted_class is not None:
            incorrect += 1

        total += 1

accuracy = (correct / total) * 100

print(f"Total samples: {total}")
print(f"Correct: {correct}")
print(f"Incorrect: {incorrect}")
print(f"Unrecognized: {unrecognized}")
print(f"Accuracy: {accuracy:.2f}%")

print("\n" + "=" * 50)
print("FINAL VALIDATION")
print("=" * 50)

print("LIF threshold checks: PASSED")
print("Radius boundary checks: PASSED")
print("Effective radius check: PASSED")
print(f"Recognition accuracy: {accuracy:.2f}%")

print("\nIMPORTANT:")
print("This is a prototype classifier using LIF spike responses.")
print("It is not yet a connected, learning SNN.")
print("Recognition accuracy alone does not prove neural learning.")
