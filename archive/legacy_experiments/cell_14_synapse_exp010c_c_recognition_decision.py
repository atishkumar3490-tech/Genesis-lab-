
import numpy as np
import math

# ==========================================================
# EXPERIMENT 010C-C
# RECOGNITION DECISION ANALYSIS
# ==========================================================

TAU = 10.0
THRESHOLD = 1.0
DT = 1.0
STEPS = 200
RADIUS = 0.75
GAIN = 2.0
SAMPLES = 200

CENTRES = np.array([
    [-4.,  0.],
    [-3.,  3.],
    [ 0.,  4.],
    [ 3.,  3.],
    [ 4.,  0.],
    [ 3., -3.],
    [ 0., -4.],
    [-3., -3.]
])

def lif(current):
    v = 0.0
    count = 0
    decay = math.exp(-DT / TAU)

    for _ in range(STEPS):
        v = current + (v - current) * decay

        if v >= THRESHOLD:
            count += 1
            v = 0.0

    return count

def score_distance(distance):
    if distance >= RADIUS:
        return 0

    similarity = 1.0 - distance / RADIUS
    current = THRESHOLD + GAIN * similarity

    return lif(current)

def classify(sample, centres=CENTRES):
    scores = []

    for centre in centres:
        distance = np.linalg.norm(sample - centre)
        scores.append(score_distance(distance))

    scores = np.array(scores)
    order = np.argsort(scores)[::-1]

    best = int(order[0])
    best_score = int(scores[best])
    second_score = int(scores[order[1]])

    if best_score == 0:
        return None, scores, 0

    margin = best_score - second_score

    return best, scores, margin


# ==========================================================
# PHASE 1: ACCEPTED ACCURACY AND COVERAGE
# ==========================================================

print("=" * 60)
print("PHASE 1: ACCEPTED ACCURACY AND COVERAGE")
print("=" * 60)

rng = np.random.default_rng(2026)

for noise in [0.15, 0.30, 0.50, 0.75, 1.00]:

    correct = 0
    incorrect = 0
    rejected = 0

    for class_id, centre in enumerate(CENTRES):

        for _ in range(SAMPLES):

            sample = centre + rng.normal(
                0, noise, size=2
            )

            predicted, scores, margin = classify(sample)

            if predicted is None:
                rejected += 1
            elif predicted == class_id:
                correct += 1
            else:
                incorrect += 1

    total = correct + incorrect + rejected
    accepted = correct + incorrect

    overall = correct / total * 100
    coverage = accepted / total * 100

    accepted_accuracy = (
        correct / accepted * 100
        if accepted else 0
    )

    print(
        f"Noise {noise:.2f} | "
        f"Overall {overall:.2f}% | "
        f"Coverage {coverage:.2f}% | "
        f"Accepted accuracy {accepted_accuracy:.2f}% | "
        f"Wrong {incorrect} | "
        f"Rejected {rejected}"
    )


# ==========================================================
# PHASE 2: CONFIDENCE MARGIN ANALYSIS
# ==========================================================

print("\n" + "=" * 60)
print("PHASE 2: CONFIDENCE MARGIN")
print("=" * 60)

rng = np.random.default_rng(300)

margins = []
correct_predictions = 0
incorrect_predictions = 0

for class_id, centre in enumerate(CENTRES):

    for _ in range(200):

        sample = centre + rng.normal(
            0, 0.30, size=2
        )

        predicted, scores, margin = classify(sample)

        if predicted is not None:

            margins.append(margin)

            if predicted == class_id:
                correct_predictions += 1
            else:
                incorrect_predictions += 1

print("Accepted predictions:", len(margins))
print("Mean score margin:", round(np.mean(margins), 2))
print("Minimum score margin:", min(margins))
print("Maximum score margin:", max(margins))
print("Correct:", correct_predictions)
print("Incorrect:", incorrect_predictions)


# ==========================================================
# PHASE 3: DISTANCE RESPONSE PROFILE
# ==========================================================

print("\n" + "=" * 60)
print("PHASE 3: DISTANCE RESPONSE PROFILE")
print("=" * 60)

for distance in np.arange(0, 0.81, 0.05):

    score = score_distance(float(distance))

    print(
        f"Distance: {distance:.2f} | "
        f"Spike score: {score}"
    )


# ==========================================================
# PHASE 4: RANDOMIZED UNKNOWN INPUTS
# ==========================================================

print("\n" + "=" * 60)
print("PHASE 4: RANDOM UNKNOWN INPUTS")
print("=" * 60)

rng = np.random.default_rng(400)

UNKNOWN_COUNT = 5000

unknown_accepted = 0
unknown_rejected = 0

for _ in range(UNKNOWN_COUNT):

    sample = rng.uniform(
        low=-10,
        high=10,
        size=2
    )

    predicted, scores, margin = classify(sample)

    if predicted is None:
        unknown_rejected += 1
    else:
        unknown_accepted += 1

print("Unknown samples:", UNKNOWN_COUNT)
print("Rejected:", unknown_rejected)
print("Accepted:", unknown_accepted)

print(
    "Unknown rejection rate:",
    round(
        unknown_rejected / UNKNOWN_COUNT * 100,
        2
    ),
    "%"
)


# ==========================================================
# PHASE 5: FINAL REPORT
# ==========================================================

print("\n" + "=" * 60)
print("EXPERIMENT 010C-C COMPLETE")
print("=" * 60)

print("This experiment evaluates decision behaviour.")
print("It does not implement learning.")
print("It does not modify prototypes.")
print("It does not implement population growth.")
