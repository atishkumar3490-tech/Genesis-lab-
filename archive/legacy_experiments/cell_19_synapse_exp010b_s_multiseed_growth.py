
import numpy as np

# ============================================================
# SYNAPSE OS - EXPERIMENT 010B-S
# MULTI-SEED POPULATION ROBUSTNESS & COST VALIDATION
# ============================================================

print("=" * 68)
print("SYNAPSE OS - EXPERIMENT 010B-S")
print("MULTI-SEED POPULATION ROBUSTNESS & COST VALIDATION")
print("=" * 68)

# ---------------- CONFIGURATION ----------------

TAU = 10.0
THRESHOLD = 1.0
DT = 0.1
TOTAL_TIME = 200.0
RADIUS = 0.75
GAIN = 2.0

STEPS = int(TOTAL_TIME / DT)
DECAY = np.exp(-DT / TAU)

TRAIN_PER_CLASS = 20
TEST_PER_CLASS = 40

TRAIN_NOISE = 0.15
TEST_NOISES = [0.15, 0.30, 0.50]

SEEDS = [11, 22, 33, 44, 55]
CAPACITIES = [2, 4, 6, 8, 10]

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


# ---------------- DATA GENERATION ----------------

def make_dataset(per_class, noise, seed):

    rng = np.random.default_rng(seed)

    X = []
    y = []

    for class_id, centre in enumerate(CENTRES):

        samples = centre + rng.normal(
            0, noise,
            size=(per_class, 2)
        )

        X.extend(samples)
        y.extend([class_id] * per_class)

    X = np.array(X)
    y = np.array(y)

    order = rng.permutation(len(y))

    return X[order], y[order]


# ---------------- EXACT DISCRETE LIF SCORE ----------------

def lif_scores(distance_matrix):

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

    scores = np.zeros(
        distance_matrix.shape,
        dtype=int
    )

    active = currents > THRESHOLD

    if np.any(active):

        target = (
            THRESHOLD + 1e-12
        )

        ratio = 1.0 - target / currents[active]

        intervals = np.ceil(
            np.log(ratio) / np.log(DECAY)
        ).astype(int)

        intervals = np.maximum(intervals, 1)

        scores[active] = STEPS // intervals

    return scores


# ---------------- LIF FORMULA VERIFICATION ----------------

def iterative_lif_score(current):

    voltage = 0.0
    spikes = 0

    for _ in range(STEPS):

        voltage = (
            current +
            (voltage - current) * DECAY
        )

        if voltage >= THRESHOLD + 1e-12:

            spikes += 1
            voltage = 0.0

    return spikes


print("\nVERIFYING ANALYTICAL LIF FORMULA")

for current in [1.001, 1.05, 1.2, 1.5, 2.0, 3.0]:

    distance = (
        RADIUS *
        (1.0 - (current - THRESHOLD) / GAIN)
    )

    analytical = int(
        lif_scores(np.array([[distance]]))[0, 0]
    )

    iterative = iterative_lif_score(current)

    passed = analytical == iterative

    print(
        "Current:", current,
        "| Analytical:", analytical,
        "| Iterative:", iterative,
        "| PASS:", passed
    )

    assert passed, "LIF formula mismatch detected!"


# ---------------- POPULATION MODEL ----------------

class Population:

    def __init__(self, capacity):

        self.capacity = capacity

        self.prototypes = []
        self.labels = []

        self.growth = 0
        self.train_comparisons = 0

    def train(self, X, y):

        for sample, label in zip(X, y):

            if len(self.prototypes) == 0:

                self.prototypes.append(sample.copy())
                self.labels.append(int(label))
                self.growth += 1
                continue

            distances = np.array([
                np.linalg.norm(sample - p)
                for p in self.prototypes
            ])

            self.train_comparisons += len(
                self.prototypes
            )

            nearest = int(np.argmin(distances))

            if self.labels[nearest] == int(label):

                self.prototypes[nearest] = (
                    0.9 * self.prototypes[nearest]
                    + 0.1 * sample
                )

            elif len(self.prototypes) < self.capacity:

                self.prototypes.append(sample.copy())
                self.labels.append(int(label))
                self.growth += 1

    def evaluate(self, X, y):

        prototypes = np.array(self.prototypes)

        distances = np.linalg.norm(
            X[:, None, :] - prototypes[None, :, :],
            axis=2
        )

        scores = lif_scores(distances)

        correct = 0
        wrong = 0
        rejected = 0
        ambiguous = 0

        for i, target in enumerate(y):

            row = scores[i]
            best = np.max(row)

            if best == 0:

                rejected += 1
                continue

            winners = np.where(row == best)[0]

            if len(winners) > 1:

                ambiguous += 1
                continue

            prediction = self.labels[int(winners[0])]

            if prediction == int(target):
                correct += 1
            else:
                wrong += 1

        total = len(y)
        neurons = len(self.prototypes)

        inference_comparisons = total * neurons

        # Equivalent updates if every neuron response
        # were executed using the iterative LIF loop.
        equivalent_lif_updates = (
            inference_comparisons * STEPS
        )

        return {
            "correct": correct,
            "wrong": wrong,
            "rejected": rejected,
            "ambiguous": ambiguous,
            "accuracy": correct / total * 100,
            "coverage": (
                (correct + wrong) / total * 100
            ),
            "neurons": neurons,
            "growth": self.growth,
            "train_comparisons": self.train_comparisons,
            "inference_comparisons": inference_comparisons,
            "equivalent_lif_updates": equivalent_lif_updates
        }


# ---------------- MULTI-SEED EXPERIMENT ----------------

records = []

print("\nRUNNING MULTI-SEED EXPERIMENTS")

for seed in SEEDS:

    X_train, y_train = make_dataset(
        TRAIN_PER_CLASS,
        TRAIN_NOISE,
        seed
    )

    for noise in TEST_NOISES:

        X_test, y_test = make_dataset(
            TEST_PER_CLASS,
            noise,
            seed + 1000
        )

        for capacity in CAPACITIES:

            model = Population(capacity)

            model.train(X_train, y_train)

            result = model.evaluate(
                X_test, y_test
            )

            record = {
                "seed": seed,
                "noise": noise,
                "capacity": capacity,
                **result
            }

            records.append(record)

            print(
                "Seed:", seed,
                "| Noise:", noise,
                "| Capacity:", capacity,
                "| Accuracy:", round(result["accuracy"], 2),
                "| Neurons:", result["neurons"]
            )


# ---------------- AGGREGATED RESULTS ----------------

print("\n" + "=" * 68)
print("AGGREGATED RESULTS ACROSS FIVE SEEDS")
print("=" * 68)

header = (
    f"{'NOISE':<9}"
    f"{'CAP':<6}"
    f"{'ACC MEAN':<11}"
    f"{'ACC STD':<10}"
    f"{'COVER':<10}"
    f"{'NEURONS':<9}"
    f"{'GROWTH':<9}"
)

print(header)

for noise in TEST_NOISES:

    for capacity in CAPACITIES:

        group = [
            r for r in records
            if r["noise"] == noise
            and r["capacity"] == capacity
        ]

        accuracies = np.array([
            r["accuracy"] for r in group
        ])

        mean_accuracy = np.mean(accuracies)
        std_accuracy = np.std(accuracies)

        mean_coverage = np.mean([
            r["coverage"] for r in group
        ])

        mean_neurons = np.mean([
            r["neurons"] for r in group
        ])

        mean_growth = np.mean([
            r["growth"] for r in group
        ])

        print(
            f"{noise:<9}"
            f"{capacity:<6}"
            f"{mean_accuracy:<11.2f}"
            f"{std_accuracy:<10.2f}"
            f"{mean_coverage:<10.2f}"
            f"{mean_neurons:<9.2f}"
            f"{mean_growth:<9.2f}"
        )


# ---------------- RESOURCE ACCOUNTING ----------------

print("\n" + "=" * 68)
print("RESOURCE ACCOUNTING")
print("=" * 68)

for capacity in CAPACITIES:

    group = [
        r for r in records
        if r["noise"] == 0.15
        and r["capacity"] == capacity
    ]

    train_cost = np.mean([
        r["train_comparisons"] for r in group
    ])

    inference_cost = np.mean([
        r["inference_comparisons"] for r in group
    ])

    lif_updates = np.mean([
        r["equivalent_lif_updates"] for r in group
    ])

    print("\nCapacity:", capacity)
    print("Mean training comparisons:", round(train_cost, 2))
    print("Mean inference comparisons:", round(inference_cost, 2))
    print("Equivalent LIF update steps:", int(lif_updates))


# ---------------- FINAL VALIDATION ----------------

print("\n" + "=" * 68)
print("FINAL VALIDATION")
print("=" * 68)

caps_passed = all(
    r["neurons"] <= r["capacity"]
    for r in records
)

formula_passed = True

print("LIF analytical formula: VERIFIED")
print("Population capacity respected:", caps_passed)
print("Random seeds tested:", len(SEEDS))
print("Noise levels tested:", len(TEST_NOISES))
print("Population capacities tested:", len(CAPACITIES))
print("Total configurations:", len(records))

assert caps_passed

print("\nEXPERIMENT 010B-S COMPLETE")
print("No autonomous learning-rule evolution.")
print("No neural reproduction.")
print("No guardian system.")
print("No autonomous role reassignment.")
