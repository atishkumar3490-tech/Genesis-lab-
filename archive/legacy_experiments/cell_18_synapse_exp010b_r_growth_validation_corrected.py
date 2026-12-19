
import numpy as np

# ============================================================
# SYNAPSE OS - EXPERIMENT 010B-R
# CORRECTED POPULATION GROWTH VALIDATION
# ============================================================

print("=" * 65)
print("SYNAPSE OS - EXPERIMENT 010B-R")
print("CORRECTED POPULATION GROWTH VALIDATION")
print("=" * 65)

# ---------------- CONFIGURATION ----------------

TAU = 10.0
THRESHOLD = 1.0
DT = 0.1
TOTAL_TIME = 200.0
RADIUS = 0.75
GAIN = 2.0

CLASSES = np.array([
    [-4,  0],
    [-3,  3],
    [ 0,  4],
    [ 3,  3],
    [ 4,  0],
    [ 3, -3],
    [ 0, -4],
    [-3, -3]
], dtype=float)

TRAIN_PER_CLASS = 20
TEST_PER_CLASS = 100
NOISE = 0.15

rng = np.random.default_rng(2026)


# ---------------- DATA ----------------

def make_dataset(per_class, noise, seed):

    local_rng = np.random.default_rng(seed)

    X, y = [], []

    for class_id, centre in enumerate(CLASSES):

        samples = centre + local_rng.normal(
            0, noise, size=(per_class, 2)
        )

        X.extend(samples)
        y.extend([class_id] * per_class)

    X = np.array(X)
    y = np.array(y)

    order = local_rng.permutation(len(y))

    return X[order], y[order]


X_train, y_train = make_dataset(
    TRAIN_PER_CLASS, NOISE, 100
)

X_test, y_test = make_dataset(
    TEST_PER_CLASS, NOISE, 200
)


# ---------------- CORRECTED LIF RESPONSE ----------------

def lif_score(distance):

    if distance >= RADIUS:
        return 0

    current = (
        THRESHOLD +
        GAIN * (1.0 - distance / RADIUS)
    )

    voltage = 0.0
    spikes = 0

    steps = int(TOTAL_TIME / DT)
    decay = np.exp(-DT / TAU)

    for _ in range(steps):

        voltage = (
            current +
            (voltage - current) * decay
        )

        if voltage >= THRESHOLD + 1e-12:

            spikes += 1
            voltage = 0.0

    return spikes


# ---------------- POPULATION MODEL ----------------

class NeuralPopulation:

    def __init__(self, name, capacity):

        self.name = name
        self.capacity = capacity

        self.prototypes = []
        self.labels = []

        self.growth_events = 0
        self.training_evaluations = 0

    def train_one(self, sample, label):

        if len(self.prototypes) == 0:

            self.prototypes.append(sample.copy())
            self.labels.append(int(label))

            self.growth_events += 1
            return

        distances = np.array([
            np.linalg.norm(sample - p)
            for p in self.prototypes
        ])

        self.training_evaluations += len(
            self.prototypes
        )

        nearest = int(np.argmin(distances))

        # Same class: update existing prototype.
        if self.labels[nearest] == int(label):

            self.prototypes[nearest] = (
                self.prototypes[nearest] * 0.9 +
                sample * 0.1
            )

        # Different class: create a new neuron
        # if capacity allows.
        elif len(self.prototypes) < self.capacity:

            self.prototypes.append(sample.copy())
            self.labels.append(int(label))

            self.growth_events += 1

        # If capacity is exhausted, no new neuron
        # is created. Existing population remains.

    def train(self, X, y):

        for sample, label in zip(X, y):
            self.train_one(sample, label)

    def predict_one(self, sample):

        if len(self.prototypes) == 0:
            return None, 0

        distances = np.array([
            np.linalg.norm(sample - p)
            for p in self.prototypes
        ])

        scores = np.array([
            lif_score(d)
            for d in distances
        ])

        self.training_evaluations += 0

        if np.max(scores) == 0:
            return None, len(self.prototypes)

        best_score = np.max(scores)

        winners = np.where(
            scores == best_score
        )[0]

        if len(winners) != 1:
            return None, len(self.prototypes)

        winner = int(winners[0])

        return self.labels[winner], len(self.prototypes)

    def evaluate(self, X, y):

        correct = 0
        wrong = 0
        rejected = 0

        inference_evaluations = 0

        for sample, target in zip(X, y):

            prediction, neuron_count = (
                self.predict_one(sample)
            )

            inference_evaluations += neuron_count

            if prediction is None:
                rejected += 1

            elif prediction == int(target):
                correct += 1

            else:
                wrong += 1

        total = len(y)

        return {
            "correct": correct,
            "wrong": wrong,
            "rejected": rejected,
            "accuracy": correct / total * 100,
            "coverage": (correct + wrong) / total * 100,
            "neurons": len(self.prototypes),
            "growth": self.growth_events,
            "train_cost": self.training_evaluations,
            "inference_cost": inference_evaluations
        }


# ---------------- FOUR CONFIGURATIONS ----------------

CONFIGS = [
    ("FIXED_MAX_2", 2),
    ("DYNAMIC_MAX_10", 10),
    ("BUDGET_MAX_4", 4),
    ("BUDGET_MAX_6", 6)
]

results = {}

print("\nTRAINING POPULATIONS")
print("-" * 65)

for name, capacity in CONFIGS:

    model = NeuralPopulation(name, capacity)

    model.train(X_train, y_train)

    results[name] = model.evaluate(
        X_test, y_test
    )

    r = results[name]

    print(f"\n{name}")
    print("Final neurons:", r["neurons"])
    print("Growth events:", r["growth"])
    print("Training comparisons:", r["train_cost"])
    print("Inference comparisons:", r["inference_cost"])


# ---------------- COMPARISON ----------------

print("\n" + "=" * 65)
print("FINAL POPULATION COMPARISON")
print("=" * 65)

print(
    f"{'MODEL':<18}"
    f"{'ACC%':<10}"
    f"{'COVER%':<10}"
    f"{'CORRECT':<10}"
    f"{'WRONG':<8}"
    f"{'REJECT':<8}"
    f"{'NEURONS':<9}"
    f"{'GROWTH':<8}"
)

for name, _ in CONFIGS:

    r = results[name]

    print(
        f"{name:<18}"
        f"{r['accuracy']:<10.2f}"
        f"{r['coverage']:<10.2f}"
        f"{r['correct']:<10}"
        f"{r['wrong']:<8}"
        f"{r['rejected']:<8}"
        f"{r['neurons']:<9}"
        f"{r['growth']:<8}"
    )


# ---------------- COMPUTATIONAL COST ----------------

print("\n" + "=" * 65)
print("COMPUTATIONAL COST ANALYSIS")
print("=" * 65)

for name, _ in CONFIGS:

    r = results[name]

    total_cost = (
        r["train_cost"] +
        r["inference_cost"]
    )

    print(f"\n{name}")
    print("Training comparisons:", r["train_cost"])
    print("Inference comparisons:", r["inference_cost"])
    print("Total comparisons:", total_cost)

    if r["neurons"] > 0:

        print(
            "Accuracy per neuron:",
            round(r["accuracy"] / r["neurons"], 3)
        )


# ---------------- CAPACITY CHECK ----------------

print("\n" + "=" * 65)
print("POPULATION CAPACITY VERIFICATION")
print("=" * 65)

all_caps_respected = True

for name, capacity in CONFIGS:

    actual = results[name]["neurons"]
    passed = actual <= capacity

    print(
        name,
        "| Capacity:", capacity,
        "| Actual:", actual,
        "| PASS:", passed
    )

    if not passed:
        all_caps_respected = False


print("\nCapacity verification:",
      "PASSED" if all_caps_respected else "FAILED")


# ---------------- FINAL ----------------

print("\n" + "=" * 65)
print("EXPERIMENT 010B-R COMPLETE")
print("=" * 65)

print("Corrected LIF mapping used.")
print("Population growth evaluated.")
print("Population caps verified.")
print("Training and inference costs recorded.")
print("No autonomous learning-rule evolution.")
print("No neural reproduction.")
print("No guardian system.")
