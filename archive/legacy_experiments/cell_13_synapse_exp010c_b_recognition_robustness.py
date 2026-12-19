
import numpy as np
import math

# ==========================================================
# EXPERIMENT 010C-B
# RECOGNITION ROBUSTNESS TEST
# ==========================================================

TAU = 10.0
THRESHOLD = 1.0
DT = 1.0
STEPS = 200

RADIUS = 0.75
MAX_CURRENT_GAIN = 2.0

SAMPLES_PER_CLASS = 200

CENTRES = np.array([
    [-4.0,  0.0],
    [-3.0,  3.0],
    [ 0.0,  4.0],
    [ 3.0,  3.0],
    [ 4.0,  0.0],
    [ 3.0, -3.0],
    [ 0.0, -4.0],
    [-3.0, -3.0]
], dtype=float)


# ==========================================================
# PHASE 1: LIF MODEL
# ==========================================================

def lif_spike_count(current):
    voltage = 0.0
    spikes = 0

    decay = math.exp(-DT / TAU)

    for _ in range(STEPS):
        voltage = current + (voltage - current) * decay

        if voltage >= THRESHOLD:
            spikes += 1
            voltage = 0.0

    return spikes


# ==========================================================
# PHASE 2: RECOGNITION MODEL
# ==========================================================

def get_similarity(distance):
    if distance >= RADIUS:
        return 0.0

    return 1.0 - distance / RADIUS


def get_current(distance):
    similarity = get_similarity(distance)
    return THRESHOLD + MAX_CURRENT_GAIN * similarity


def recognize(sample):

    scores = []

    for centre in CENTRES:
        distance = np.linalg.norm(sample - centre)

        current = get_current(distance)

        score = lif_spike_count(current)

        scores.append(score)

    best_score = max(scores)

    if best_score == 0:
        return None, scores

    predicted_class = int(np.argmax(scores))

    return predicted_class, scores


# ==========================================================
# PHASE 3: DATA GENERATION
# ==========================================================

def generate_dataset(noise, seed):

    rng = np.random.default_rng(seed)

    samples = []
    labels = []

    for class_id, centre in enumerate(CENTRES):

        for _ in range(SAMPLES_PER_CLASS):

            sample = centre + rng.normal(
                0,
                noise,
                size=2
            )

            samples.append(sample)
            labels.append(class_id)

    return np.array(samples), np.array(labels)


# ==========================================================
# PHASE 4: ROBUSTNESS TEST
# ==========================================================

print("=" * 65)
print("PHASE 4: NOISE ROBUSTNESS")
print("=" * 65)

noise_levels = [0.15, 0.30, 0.50, 0.75, 1.00]

for noise in noise_levels:

    samples, labels = generate_dataset(
        noise=noise,
        seed=42
    )

    correct = 0
    incorrect = 0
    rejected = 0

    for sample, true_label in zip(samples, labels):

        predicted, scores = recognize(sample)

        if predicted is None:
            rejected += 1

        elif predicted == true_label:
            correct += 1

        else:
            incorrect += 1

    total = len(labels)

    accuracy = correct / total * 100
    rejection = rejected / total * 100

    print(
        f"Noise: {noise:.2f} | "
        f"Accuracy: {accuracy:.2f}% | "
        f"Incorrect: {incorrect} | "
        f"Rejected: {rejected} | "
        f"Rejection: {rejection:.2f}%"
    )


# ==========================================================
# PHASE 5: RANDOM SEED CONSISTENCY
# ==========================================================

print("\n" + "=" * 65)
print("PHASE 5: RANDOM SEED CONSISTENCY")
print("=" * 65)

seed_results = []

for seed in range(10):

    samples, labels = generate_dataset(
        noise=0.30,
        seed=seed
    )

    correct = 0

    for sample, true_label in zip(samples, labels):

        predicted, _ = recognize(sample)

        if predicted == true_label:
            correct += 1

    accuracy = correct / len(labels) * 100

    seed_results.append(accuracy)

    print(
        f"Seed {seed:02d} | "
        f"Accuracy: {accuracy:.2f}%"
    )

print(
    "\nMean accuracy:",
    round(np.mean(seed_results), 2)
)

print(
    "Standard deviation:",
    round(np.std(seed_results), 2)
)


# ==========================================================
# PHASE 6: UNKNOWN INPUT REJECTION
# ==========================================================

print("\n" + "=" * 65)
print("PHASE 6: UNKNOWN INPUT REJECTION")
print("=" * 65)

unknown_samples = np.array([
    [0.0, 0.0],
    [10.0, 10.0],
    [-10.0, 10.0],
    [0.0, 10.0],
    [10.0, 0.0],
    [-10.0, -10.0]
])

unknown_rejected = 0

for index, sample in enumerate(unknown_samples):

    predicted, scores = recognize(sample)

    if predicted is None:
        unknown_rejected += 1
        status = "REJECTED"
    else:
        status = f"CLASSIFIED AS {predicted}"

    print(
        f"Unknown {index + 1} | "
        f"Input: {sample} | "
        f"Result: {status}"
    )

unknown_rejection_rate = (
    unknown_rejected / len(unknown_samples)
) * 100

print(
    "\nUnknown rejection rate:",
    round(unknown_rejection_rate, 2),
    "%"
)


# ==========================================================
# PHASE 7: CLOSE-CLASS CONFUSION TEST
# ==========================================================

print("\n" + "=" * 65)
print("PHASE 7: CLOSE-CLASS CONFUSION")
print("=" * 65)

close_centres = np.array([
    [0.0, 0.0],
    [0.5, 0.0],
    [1.0, 0.0],
    [1.5, 0.0]
])

close_rng = np.random.default_rng(100)

confusion = np.zeros((4, 5), dtype=int)

for true_class, centre in enumerate(close_centres):

    for _ in range(200):

        sample = centre + close_rng.normal(
            0,
            0.15,
            size=2
        )

        scores = []

        for prototype in close_centres:

            distance = np.linalg.norm(
                sample - prototype
            )

            current = get_current(distance)

            scores.append(
                lif_spike_count(current)
            )

        best_score = max(scores)

        if best_score == 0:
            predicted = 4  # Rejected
        else:
            predicted = int(np.argmax(scores))

        confusion[true_class, predicted] += 1

print("\nConfusion Matrix")
print("Columns 0-3 = predicted classes, 4 = rejected")
print(confusion)

close_correct = np.trace(confusion[:, :4])
close_total = np.sum(confusion)

print(
    "\nClose-class accuracy:",
    round(close_correct / close_total * 100, 2),
    "%"
)

print("\n" + "=" * 65)
print("EXPERIMENT 010C-B COMPLETE")
print("=" * 65)

print("This is a prototype classifier,")
print("not a connected learning SNN.")

print("No automatic learning or population growth")
print("is implemented in this experiment.")
