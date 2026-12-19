
import numpy as np

# ============================================================
# SYNAPSE OS
# EXPERIMENT 010C-F
# TEMPORAL ENCODING vs SPIKE-COUNT ENCODING
# ============================================================

print("=" * 65)
print("SYNAPSE OS - EXPERIMENT 010C-F")
print("TEMPORAL ENCODING vs SPIKE-COUNT ENCODING")
print("=" * 65)

# ---------------- CONFIGURATION ----------------

TAU = 10.0
THRESHOLD = 1.0
DT = 0.1
TOTAL_TIME = 200.0
RADIUS = 0.75
GAIN = 2.0

SAMPLES_PER_CLASS = 100
NOISE_LEVELS = [0.15, 0.30, 0.50]

CENTRES = np.array([
    [-4,  0],
    [-3,  3],
    [ 0,  4],
    [ 3,  3],
    [ 4,  0],
    [ 3, -3],
    [ 0, -4],
    [-3, -3]
], dtype=float)

NUM_CLASSES = len(CENTRES)
STEPS = int(TOTAL_TIME / DT)

rng = np.random.default_rng(42)

# ---------------- DATA GENERATION ----------------

def generate_data(noise):
    inputs = []
    labels = []

    for class_id, centre in enumerate(CENTRES):
        samples = centre + rng.normal(
            0, noise,
            size=(SAMPLES_PER_CLASS, 2)
        )

        inputs.append(samples)
        labels.extend([class_id] * SAMPLES_PER_CLASS)

    return np.vstack(inputs), np.array(labels)


# ---------------- LIF RESPONSE ----------------

def lif_population_response(distance_matrix):

    # Each row = one input
    # Each column = one prototype neuron

    similarity = np.clip(
        1.0 - distance_matrix / RADIUS,
        0.0,
        1.0
    )

    currents = np.where(
        distance_matrix < RADIUS,
        THRESHOLD + GAIN * similarity,
        THRESHOLD
    )

    voltage = np.zeros_like(currents)

    spike_counts = np.zeros(
        currents.shape,
        dtype=int
    )

    first_latency = np.full(
        currents.shape,
        np.inf
    )

    decay = np.exp(-DT / TAU)

    for step in range(STEPS):

        voltage = (
            currents +
            (voltage - currents) * decay
        )

        fired = voltage >= THRESHOLD + 1e-12

        # Record first spike only once
        new_spikes = fired & (spike_counts == 0)

        first_latency[new_spikes] = (
            (step + 1) * DT
        )

        spike_counts += fired.astype(int)

        # Reset fired neurons
        voltage[fired] = 0.0

    return spike_counts, first_latency


# ---------------- DECISION METRICS ----------------

def evaluate_method(scores, labels, method):

    correct = 0
    wrong = 0
    rejected = 0
    ambiguous = 0

    for i in range(len(labels)):

        row = scores[i]

        if method == "count":

            active = row > 0

            if not np.any(active):
                rejected += 1
                continue

            best = np.max(row)
            winners = np.where(row == best)[0]

        elif method == "latency":

            active = np.isfinite(row)

            if not np.any(active):
                rejected += 1
                continue

            best = np.min(row[active])
            winners = np.where(row == best)[0]

        if len(winners) > 1:
            ambiguous += 1
            continue

        prediction = int(winners[0])

        if prediction == labels[i]:
            correct += 1
        else:
            wrong += 1

    total = len(labels)
    accepted = correct + wrong

    return {
        "correct": correct,
        "wrong": wrong,
        "rejected": rejected,
        "ambiguous": ambiguous,
        "coverage": accepted / total * 100,
        "accepted_accuracy": (
            correct / accepted * 100
            if accepted else 0
        ),
        "overall_accuracy": correct / total * 100
    }


# ---------------- EXPERIMENT ----------------

all_results = {}

for noise in NOISE_LEVELS:

    print("\n" + "=" * 65)
    print(f"NOISE LEVEL: {noise}")
    print("=" * 65)

    X, y = generate_data(noise)

    # Distance from every input to every prototype
    distances = np.linalg.norm(
        X[:, None, :] - CENTRES[None, :, :],
        axis=2
    )

    spike_counts, first_latencies = (
        lif_population_response(distances)
    )

    count_result = evaluate_method(
        spike_counts,
        y,
        "count"
    )

    latency_result = evaluate_method(
        first_latencies,
        y,
        "latency"
    )

    all_results[noise] = {
        "count": count_result,
        "latency": latency_result
    }

    # Compare unique decisions only
    count_active = spike_counts > 0
    latency_active = np.isfinite(first_latencies)

    count_unique = (
        count_active.any(axis=1) &
        (np.sum(
            spike_counts == spike_counts.max(axis=1, keepdims=True),
            axis=1
        ) == 1)
    )

    latency_min = np.min(
        first_latencies,
        axis=1
    )

    latency_unique = (
        latency_active.any(axis=1) &
        (np.sum(
            first_latencies == latency_min[:, None],
            axis=1
        ) == 1)
    )

    both_unique = count_unique & latency_unique

    count_prediction = np.argmax(
        spike_counts,
        axis=1
    )

    latency_prediction = np.argmin(
        first_latencies,
        axis=1
    )

    agreement = (
        np.mean(
            count_prediction[both_unique] ==
            latency_prediction[both_unique]
        ) * 100
        if np.any(both_unique) else 0
    )

    print("\nCOUNT-BASED METHOD")
    for key, value in count_result.items():
        print(f"{key}: {value:.2f}" if isinstance(value, float)
              else f"{key}: {value}")

    print("\nLATENCY-BASED METHOD")
    for key, value in latency_result.items():
        print(f"{key}: {value:.2f}" if isinstance(value, float)
              else f"{key}: {value}")

    print("\nDECISION AGREEMENT")
    print("Inputs with unique decisions in both:", np.sum(both_unique))
    print("Count vs latency agreement:", round(agreement, 2), "%")


# ---------------- FINAL COMPARISON ----------------

print("\n" + "=" * 65)
print("FINAL COMPARISON")
print("=" * 65)

print(
    f"{'Noise':<10}"
    f"{'Method':<12}"
    f"{'Overall':<12}"
    f"{'Coverage':<12}"
    f"{'Wrong':<10}"
    f"{'Rejected':<10}"
    f"{'Ambiguous':<10}"
)

for noise in NOISE_LEVELS:

    for method in ["count", "latency"]:

        result = all_results[noise][method]

        print(
            f"{noise:<10}"
            f"{method:<12}"
            f"{result['overall_accuracy']:<12.2f}"
            f"{result['coverage']:<12.2f}"
            f"{result['wrong']:<10}"
            f"{result['rejected']:<10}"
            f"{result['ambiguous']:<10}"
        )


# ---------------- EXPERIMENT BOUNDARY ----------------

print("\n" + "=" * 65)
print("EXPERIMENT 010C-F COMPLETE")
print("=" * 65)

print("Timestep:", DT)
print("Total simulated time:", TOTAL_TIME)
print("Prototype count:", NUM_CLASSES)
print("Noise levels:", NOISE_LEVELS)

print("\nNo learning rules changed.")
print("No prototypes changed.")
print("No population growth implemented.")
print("No autonomous architecture modification.")
