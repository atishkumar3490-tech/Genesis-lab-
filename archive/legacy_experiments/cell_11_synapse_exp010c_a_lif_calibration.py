
import numpy as np

# ============================================================
# SYNAPSE OS — EXPERIMENT 010C-A
# LIF CALIBRATION & RECOGNITION VERIFICATION
# ============================================================

print("=" * 65)
print("SYNAPSE OS — EXPERIMENT 010C-A")
print("LIF CALIBRATION & RECOGNITION VERIFICATION")
print("=" * 65)

# ------------------------------------------------------------
# PHASE 1: LIF NEURON CALIBRATION
# ------------------------------------------------------------

TAU = 10.0
THRESHOLD = 1.0
STEPS = 100
DT = 1.0

def lif_response(current):

    voltage = 0.0
    spikes = 0

    for _ in range(STEPS):

        voltage += (
            DT / TAU
        ) * (-voltage + current)

        if voltage >= THRESHOLD:

            spikes += 1
            voltage = 0.0

    return spikes, voltage


print("\nPHASE 1: LIF CALIBRATION")
print("-" * 65)

currents = [0.50, 0.80, 0.95, 1.00, 1.05, 1.20, 1.50, 2.00]

for current in currents:

    spikes, final_voltage = lif_response(current)

    print(
        f"Current: {current:.2f} | "
        f"Spikes: {spikes:3d} | "
        f"Final voltage: {final_voltage:.4f}"
    )

# ------------------------------------------------------------
# PHASE 2: RECOGNITION BOUNDARY
# ------------------------------------------------------------

print("\nPHASE 2: RECOGNITION BOUNDARY")
print("-" * 65)

RADIUS = 0.75
MAX_CURRENT = 1.5

distances = [0.0, 0.10, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.70, 0.75, 0.80]

for distance in distances:

    similarity = max(
        0.0,
        1.0 - distance / RADIUS
    )

    current = MAX_CURRENT * similarity

    spikes, _ = lif_response(current)

    recognized = spikes > 0

    print(
        f"Distance: {distance:.2f} | "
        f"Current: {current:.3f} | "
        f"Spikes: {spikes:3d} | "
        f"Recognized: {recognized}"
    )

# ------------------------------------------------------------
# PHASE 3: EFFECTIVE RECOGNITION RANGE
# ------------------------------------------------------------

print("\nPHASE 3: EFFECTIVE RECOGNITION RANGE")
print("-" * 65)

valid_distances = []

for distance in np.linspace(0, RADIUS, 1001):

    similarity = max(
        0.0,
        1.0 - distance / RADIUS
    )

    current = MAX_CURRENT * similarity

    spikes, _ = lif_response(current)

    if spikes > 0:
        valid_distances.append(distance)

if valid_distances:

    effective_radius = max(valid_distances)

else:

    effective_radius = 0.0

print(f"Configured radius: {RADIUS:.4f}")
print(f"Effective radius:  {effective_radius:.4f}")

# ------------------------------------------------------------
# PHASE 4: CORRECTED RECOGNITION TEST
# ------------------------------------------------------------

print("\nPHASE 4: RECOGNITION VERIFICATION")
print("-" * 65)

centers = {
    0: np.array([-4.0, 0.0]),
    1: np.array([-3.0, 3.0]),
    2: np.array([0.0, 4.0]),
    3: np.array([3.0, 3.0]),
    4: np.array([4.0, 0.0]),
    5: np.array([3.0, -3.0]),
    6: np.array([0.0, -4.0]),
    7: np.array([-3.0, -3.0])
}

def recognize(point, prototypes):

    best_label = None
    best_spikes = 0

    for label, prototype in prototypes.items():

        distance = np.linalg.norm(
            point - prototype
        )

        similarity = max(
            0.0,
            1.0 - distance / RADIUS
        )

        current = MAX_CURRENT * similarity

        spikes, _ = lif_response(current)

        if spikes > best_spikes:

            best_spikes = spikes
            best_label = label

    return best_label


rng = np.random.default_rng(2026)

correct = 0
total = 0

for label, center in centers.items():

    for _ in range(20):

        point = center + rng.normal(0, 0.15, 2)

        prediction = recognize(point, centers)

        if prediction == label:
            correct += 1

        total += 1

accuracy = correct / total * 100

print(f"Total test samples: {total}")
print(f"Correct predictions: {correct}")
print(f"Recognition accuracy: {accuracy:.2f}%")

# ------------------------------------------------------------
# PHASE 5: FINAL DIAGNOSTIC
# ------------------------------------------------------------

print("\n" + "=" * 65)
print("EXPERIMENT 010C-A DIAGNOSTIC")
print("=" * 65)

if effective_radius < RADIUS * 0.5:

    print("WARNING: Effective recognition range is too narrow.")

else:

    print("LIF recognition range is measurable.")

if accuracy >= 95:

    print("Recognition verification: STRONG")

elif accuracy >= 75:

    print("Recognition verification: MODERATE")

else:

    print("Recognition verification: NEEDS INVESTIGATION")

print("\nEXPERIMENT 010C-A COMPLETED.")
