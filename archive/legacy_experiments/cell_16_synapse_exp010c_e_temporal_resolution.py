
import numpy as np
import math

# ==========================================================
# EXPERIMENT 010C-E
# TEMPORAL RESOLUTION & SPIKE PRECISION
# ==========================================================

TAU = 10.0
THRESHOLD = 1.0
TOTAL_TIME = 200.0

RADIUS = 0.75
GAIN = 2.0

TIME_STEPS = [1.0, 0.5, 0.1]

DISTANCES = np.linspace(0.0, 0.74, 75)


# ==========================================================
# PHASE 1: EXACT DISCRETE LIF MODEL
# ==========================================================

def lif_analysis(current, dt):

    voltage = 0.0
    spikes = 0
    spike_times = []

    decay = math.exp(-dt / TAU)

    steps = int(round(TOTAL_TIME / dt))

    for step in range(steps):

        voltage = current + (voltage - current) * decay

        if voltage >= THRESHOLD:

            spikes += 1

            spike_times.append((step + 1) * dt)

            voltage = 0.0

    if len(spike_times) >= 2:

        intervals = np.diff(spike_times)

        mean_interval = float(np.mean(intervals))

    else:
        mean_interval = None

    first_spike = (
        spike_times[0]
        if spike_times
        else None
    )

    return {
        "spikes": spikes,
        "first_spike": first_spike,
        "mean_interval": mean_interval,
        "final_voltage": voltage,
        "spike_times": spike_times
    }


# ==========================================================
# PHASE 2: INPUT CURRENT MAPPING
# ==========================================================

def get_current(distance):

    if distance >= RADIUS:
        return THRESHOLD

    similarity = 1.0 - distance / RADIUS

    return THRESHOLD + GAIN * similarity


# ==========================================================
# PHASE 3: TEMPORAL RESOLUTION COMPARISON
# ==========================================================

print("=" * 70)
print("PHASE 3: TEMPORAL RESOLUTION COMPARISON")
print("=" * 70)

all_results = {}

for dt in TIME_STEPS:

    scores = []
    first_latencies = []

    for distance in DISTANCES:

        current = get_current(float(distance))

        result = lif_analysis(current, dt)

        scores.append(result["spikes"])

        first_latencies.append(
            result["first_spike"]
        )

    scores = np.array(scores)

    valid_latencies = [
        x for x in first_latencies
        if x is not None
    ]

    unique_scores = len(np.unique(scores))

    plateaus = len(scores) - unique_scores

    monotonic = bool(
        np.all(np.diff(scores) <= 0)
    )

    all_results[dt] = {
        "scores": scores,
        "latencies": first_latencies
    }

    print(f"\nDT: {dt}")

    print("Total distance samples:", len(scores))
    print("Unique spike scores:", unique_scores)
    print("Repeated score positions:", plateaus)

    print("Maximum spike count:", int(np.max(scores)))
    print("Minimum spike count:", int(np.min(scores)))

    print("Monotonic response:", monotonic)

    if valid_latencies:

        print(
            "Mean first-spike latency:",
            round(float(np.mean(valid_latencies)), 4)
        )


# ==========================================================
# PHASE 4: DISTANCE RESPONSE DETAIL
# ==========================================================

print("\n" + "=" * 70)
print("PHASE 4: DISTANCE RESPONSE DETAIL")
print("=" * 70)

selected_distances = [
    0.00,
    0.05,
    0.10,
    0.15,
    0.20,
    0.30,
    0.40,
    0.50,
    0.60,
    0.70,
    0.74
]

for distance in selected_distances:

    current = get_current(distance)

    print(f"\nDistance: {distance:.3f}")
    print(f"Current: {current:.5f}")

    for dt in TIME_STEPS:

        result = lif_analysis(current, dt)

        latency = result["first_spike"]

        print(
            f"DT={dt:.2f} | "
            f"Spikes={result['spikes']} | "
            f"First latency={latency}"
        )


# ==========================================================
# PHASE 5: SCORE COLLISION ANALYSIS
# ==========================================================

print("\n" + "=" * 70)
print("PHASE 5: SCORE COLLISION ANALYSIS")
print("=" * 70)

for dt in TIME_STEPS:

    scores = all_results[dt]["scores"]

    score_groups = {}

    for distance, score in zip(DISTANCES, scores):

        score_groups.setdefault(
            int(score), []
        ).append(float(distance))

    repeated_groups = {
        score: values
        for score, values in score_groups.items()
        if len(values) > 1
    }

    print(f"\nDT: {dt}")

    print(
        "Number of repeated score groups:",
        len(repeated_groups)
    )

    for score, values in list(repeated_groups.items())[:5]:

        print(
            f"Score {score} | "
            f"Distance range "
            f"{min(values):.3f}-{max(values):.3f}"
        )


# ==========================================================
# PHASE 6: BOUNDARY VERIFICATION
# ==========================================================

print("\n" + "=" * 70)
print("PHASE 6: BOUNDARY VERIFICATION")
print("=" * 70)

for dt in TIME_STEPS:

    inside = lif_analysis(
        get_current(0.749),
        dt
    )

    boundary = lif_analysis(
        get_current(0.750),
        dt
    )

    outside = lif_analysis(
        get_current(0.751),
        dt
    )

    print(f"\nDT: {dt}")

    print("Inside radius spikes:", inside["spikes"])
    print("At boundary spikes:", boundary["spikes"])
    print("Outside radius spikes:", outside["spikes"])

    assert inside["spikes"] > 0
    assert boundary["spikes"] == 0
    assert outside["spikes"] == 0

print("\nBoundary verification: PASSED")


# ==========================================================
# PHASE 7: FINAL SUMMARY
# ==========================================================

print("\n" + "=" * 70)
print("EXPERIMENT 010C-E COMPLETE")
print("=" * 70)

print("Temporal resolutions compared:", TIME_STEPS)
print("Distance sensitivity evaluated.")
print("Spike score collisions evaluated.")
print("First-spike latency evaluated.")
print("Recognition boundary verified.")

print("\nNo learning rules changed.")
print("No prototypes changed.")
print("No population growth implemented.")
