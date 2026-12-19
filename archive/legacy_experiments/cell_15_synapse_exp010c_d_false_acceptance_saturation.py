
import numpy as np
import math

# ==========================================================
# EXPERIMENT 010C-D
# FALSE ACCEPTANCE & SPIKE SATURATION ANALYSIS
# ==========================================================

TAU = 10.0
THRESHOLD = 1.0
DT = 1.0
STEPS = 200
RADIUS = 0.75
GAIN = 2.0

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

# ==========================================================
# PHASE 1: LIF MODEL
# ==========================================================

def lif(current):
    voltage = 0.0
    spikes = 0
    decay = math.exp(-DT / TAU)

    for _ in range(STEPS):
        voltage = current + (voltage - current) * decay

        if voltage >= THRESHOLD:
            spikes += 1
            voltage = 0.0

    return spikes


def score_distance(distance):

    if distance >= RADIUS:
        return 0

    similarity = 1.0 - distance / RADIUS
    current = THRESHOLD + GAIN * similarity

    return lif(current)


def analyze(sample):

    distances = np.linalg.norm(
        CENTRES - sample,
        axis=1
    )

    scores = np.array([
        score_distance(d)
        for d in distances
    ])

    order = np.argsort(scores)[::-1]

    best_index = int(order[0])
    best_score = int(scores[best_index])
    second_score = int(scores[order[1]])

    nearest_distance = float(distances[best_index])

    if best_score == 0:
        predicted = None
        margin = 0
    else:
        predicted = best_index
        margin = best_score - second_score

    return {
        "predicted": predicted,
        "nearest_distance": nearest_distance,
        "best_score": best_score,
        "second_score": second_score,
        "margin": margin,
        "scores": scores
    }


# ==========================================================
# PHASE 2: REPRODUCE UNKNOWN INPUT TEST
# ==========================================================

print("=" * 65)
print("PHASE 2: UNKNOWN INPUT REPRODUCTION")
print("=" * 65)

rng = np.random.default_rng(400)

unknown_samples = rng.uniform(
    low=-10,
    high=10,
    size=(5000, 2)
)

accepted = []
rejected = []

for sample in unknown_samples:

    result = analyze(sample)

    if result["predicted"] is None:
        rejected.append((sample, result))
    else:
        accepted.append((sample, result))

print("Total unknown:", len(unknown_samples))
print("Accepted:", len(accepted))
print("Rejected:", len(rejected))

print(
    "Rejection rate:",
    round(len(rejected) / len(unknown_samples) * 100, 2),
    "%"
)


# ==========================================================
# PHASE 3: FALSE ACCEPTANCE DISTANCE ANALYSIS
# ==========================================================

print("\n" + "=" * 65)
print("PHASE 3: ACCEPTED UNKNOWN DISTANCES")
print("=" * 65)

if accepted:

    distances = np.array([
        result["nearest_distance"]
        for sample, result in accepted
    ])

    scores = np.array([
        result["best_score"]
        for sample, result in accepted
    ])

    margins = np.array([
        result["margin"]
        for sample, result in accepted
    ])

    print("Mean nearest distance:", round(np.mean(distances), 4))
    print("Minimum distance:", round(np.min(distances), 4))
    print("Maximum distance:", round(np.max(distances), 4))

    print("Mean spike score:", round(np.mean(scores), 2))
    print("Minimum spike score:", np.min(scores))
    print("Maximum spike score:", np.max(scores))

    print("Mean score margin:", round(np.mean(margins), 2))
    print("Minimum score margin:", np.min(margins))
    print("Maximum score margin:", np.max(margins))

    print("\nFirst 10 accepted unknown inputs:")

    for i, (sample, result) in enumerate(accepted[:10]):

        print(
            f"{i+1:02d} | "
            f"Input: {np.round(sample, 3)} | "
            f"Class: {result['predicted']} | "
            f"Distance: {result['nearest_distance']:.4f} | "
            f"Score: {result['best_score']} | "
            f"Margin: {result['margin']}"
        )

else:
    print("No unknown inputs were accepted.")


# ==========================================================
# PHASE 4: DISTANCE BIN ANALYSIS
# ==========================================================

print("\n" + "=" * 65)
print("PHASE 4: DISTANCE BIN ANALYSIS")
print("=" * 65)

if accepted:

    bins = [
        (0.00, 0.10),
        (0.10, 0.20),
        (0.20, 0.30),
        (0.30, 0.40),
        (0.40, 0.50),
        (0.50, 0.60),
        (0.60, 0.70),
        (0.70, 0.75)
    ]

    for lower, upper in bins:

        count = sum(
            lower <= result["nearest_distance"] < upper
            for sample, result in accepted
        )

        print(
            f"Distance {lower:.2f}-{upper:.2f} | "
            f"Accepted unknowns: {count}"
        )


# ==========================================================
# PHASE 5: SPIKE SATURATION ANALYSIS
# ==========================================================

print("\n" + "=" * 65)
print("PHASE 5: SPIKE SATURATION")
print("=" * 65)

distance_grid = np.linspace(0, 0.75, 31)

for distance in distance_grid:

    score = score_distance(float(distance))

    print(
        f"Distance: {distance:.3f} | "
        f"Spike score: {score}"
    )


# ==========================================================
# PHASE 6: CLASS MIDPOINT TEST
# ==========================================================

print("\n" + "=" * 65)
print("PHASE 6: CLASS MIDPOINT TEST")
print("=" * 65)

midpoint_samples = []

for i in range(len(CENTRES)):

    for j in range(i + 1, len(CENTRES)):

        midpoint = (CENTRES[i] + CENTRES[j]) / 2.0

        midpoint_samples.append((i, j, midpoint))

for i, j, sample in midpoint_samples:

    result = analyze(sample)

    status = (
        "REJECTED"
        if result["predicted"] is None
        else f"CLASSIFIED AS {result['predicted']}"
    )

    print(
        f"Classes {i}-{j} | "
        f"Midpoint {np.round(sample, 2)} | "
        f"{status} | "
        f"Distance {result['nearest_distance']:.3f} | "
        f"Margin {result['margin']}"
    )


# ==========================================================
# PHASE 7: FINAL SUMMARY
# ==========================================================

print("\n" + "=" * 65)
print("EXPERIMENT 010C-D COMPLETE")
print("=" * 65)

print("False acceptance analysis: COMPLETE")
print("Distance analysis: COMPLETE")
print("Spike saturation analysis: COMPLETE")
print("Midpoint analysis: COMPLETE")

print("\nNo learning rules were changed.")
print("No prototypes were modified.")
print("No population growth was implemented.")
