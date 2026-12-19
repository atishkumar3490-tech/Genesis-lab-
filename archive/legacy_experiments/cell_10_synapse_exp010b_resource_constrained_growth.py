
import numpy as np

# ============================================================
# SYNAPSE OS — EXPERIMENT 010B
# POPULATION GROWTH UNDER RESOURCE CONSTRAINTS
# ============================================================

# -----------------------------
# CONFIGURATION
# -----------------------------

TRIALS = 10

INITIAL_NEURONS = 2

GROWTH_ERROR_THRESHOLD = 3

LIF_TAU = 10.0
LIF_THRESHOLD = 1.0
LIF_STEPS = 30

RECOGNITION_RADIUS = 0.75

# Four population strategies
SYSTEM_CONFIGS = {
    "Fixed": {
        "growth": False,
        "max_neurons": 2
    },
    "Dynamic": {
        "growth": True,
        "max_neurons": 10
    },
    "Resource-Aware-4": {
        "growth": True,
        "max_neurons": 4
    },
    "Resource-Aware-6": {
        "growth": True,
        "max_neurons": 6
    }
}

# -----------------------------
# EIGHT INPUT CLASSES
# -----------------------------

CENTERS = {
    0: np.array([-4.0,  0.0]),
    1: np.array([-3.0,  3.0]),
    2: np.array([ 0.0,  4.0]),
    3: np.array([ 3.0,  3.0]),
    4: np.array([ 4.0,  0.0]),
    5: np.array([ 3.0, -3.0]),
    6: np.array([ 0.0, -4.0]),
    7: np.array([-3.0, -3.0])
}

# -----------------------------
# LIF RESPONSE
# -----------------------------

def lif_spike_count(current):

    voltage = 0.0
    spikes = 0

    for _ in range(LIF_STEPS):

        voltage += (
            (-voltage + current) / LIF_TAU
        )

        if voltage >= LIF_THRESHOLD:
            spikes += 1
            voltage = 0.0

    return spikes


# -----------------------------
# DATA GENERATION
# -----------------------------

def generate_data(rng):

    training = []
    testing = []

    for label, center in CENTERS.items():

        for _ in range(20):

            point = center + rng.normal(0, 0.15, 2)

            training.append((point, label))

        for _ in range(10):

            point = center + rng.normal(0, 0.15, 2)

            testing.append((point, label))

    rng.shuffle(training)
    rng.shuffle(testing)

    return training, testing


# -----------------------------
# NEURAL POPULATION
# -----------------------------

class NeuralPopulation:

    def __init__(self, name, growth, max_neurons):

        self.name = name
        self.growth = growth
        self.max_neurons = max_neurons

        self.neurons = []

        self.errors = {i: 0 for i in CENTERS}
        self.pending = {i: [] for i in CENTERS}

        self.growth_events = 0
        self.evaluations = 0

        # Same initial population in every system
        for label in [0, 1]:

            self.create_neuron(CENTERS[label], label)

    def create_neuron(self, prototype, label):

        self.neurons.append({
            "prototype": np.array(prototype, dtype=float),
            "label": label
        })

    # -------------------------
    # Prediction
    # -------------------------

    def predict(self, point):

        best_label = None
        best_spikes = 0

        for neuron in self.neurons:

            distance = np.linalg.norm(
                point - neuron["prototype"]
            )

            similarity = max(
                0.0,
                1.0 - distance / RECOGNITION_RADIUS
            )

            current = 1.5 * similarity

            spikes = lif_spike_count(current)

            self.evaluations += 1

            if spikes > best_spikes:

                best_spikes = spikes
                best_label = neuron["label"]

        return best_label

    # -------------------------
    # Growth rule
    # -------------------------

    def observe(self, point, true_label):

        prediction = self.predict(point)

        if prediction == true_label:
            return

        if not self.growth:
            return

        self.errors[true_label] += 1

        self.pending[true_label].append(
            np.array(point)
        )

        if (
            self.errors[true_label] >= GROWTH_ERROR_THRESHOLD
            and len(self.neurons) < self.max_neurons
        ):

            recent = self.pending[true_label][-3:]

            prototype = np.mean(recent, axis=0)

            self.create_neuron(prototype, true_label)

            self.growth_events += 1

            self.errors[true_label] = 0
            self.pending[true_label] = []

    # -------------------------
    # Training
    # -------------------------

    def train(self, training_data):

        for point, label in training_data:

            self.observe(point, label)

    # -------------------------
    # Evaluation
    # -------------------------

    def evaluate(self, testing_data):

        correct = 0

        for point, label in testing_data:

            if self.predict(point) == label:
                correct += 1

        return 100.0 * correct / len(testing_data)


# ============================================================
# RUN EXPERIMENTS
# ============================================================

all_results = {}

print("=" * 65)
print("SYNAPSE OS — EXPERIMENT 010B")
print("POPULATION GROWTH UNDER RESOURCE CONSTRAINTS")
print("=" * 65)

for system_name, config in SYSTEM_CONFIGS.items():

    all_results[system_name] = []

    print("\nSYSTEM:", system_name)

    for trial in range(TRIALS):

        rng = np.random.default_rng(1000 + trial)

        training_data, testing_data = generate_data(rng)

        system = NeuralPopulation(
            system_name,
            config["growth"],
            config["max_neurons"]
        )

        system.train(training_data)

        accuracy = system.evaluate(testing_data)

        result = {
            "accuracy": accuracy,
            "neurons": len(system.neurons),
            "growth": system.growth_events,
            "evaluations": system.evaluations
        }

        all_results[system_name].append(result)

        print(
            f"Trial {trial + 1:02d} | "
            f"Accuracy: {accuracy:6.2f}% | "
            f"Neurons: {len(system.neurons):2d} | "
            f"Growth: {system.growth_events:2d} | "
            f"Evaluations: {system.evaluations}"
        )


# ============================================================
# AGGREGATE RESULTS
# ============================================================

print("\n" + "=" * 65)
print("FINAL AGGREGATED RESULTS")
print("=" * 65)

for name, results in all_results.items():

    accuracies = np.array(
        [r["accuracy"] for r in results]
    )

    neuron_counts = np.array(
        [r["neurons"] for r in results]
    )

    growth_counts = np.array(
        [r["growth"] for r in results]
    )

    evaluations = np.array(
        [r["evaluations"] for r in results]
    )

    print(f"\n{name}")

    print(
        f"Mean accuracy: "
        f"{np.mean(accuracies):.2f}%"
    )

    print(
        f"Accuracy standard deviation: "
        f"{np.std(accuracies):.2f}"
    )

    print(
        f"Mean final neurons: "
        f"{np.mean(neuron_counts):.2f}"
    )

    print(
        f"Mean growth events: "
        f"{np.mean(growth_counts):.2f}"
    )

    print(
        f"Mean neuron evaluations: "
        f"{np.mean(evaluations):.2f}"
    )

# ============================================================
# RESOURCE CONSTRAINT CHECK
# ============================================================

print("\n" + "=" * 65)
print("RESOURCE LIMIT VERIFICATION")
print("=" * 65)

for name, config in SYSTEM_CONFIGS.items():

    maximum_observed = max(
        r["neurons"]
        for r in all_results[name]
    )

    print(
        f"{name:22s} | "
        f"Limit: {config['max_neurons']:2d} | "
        f"Maximum observed: {maximum_observed:2d} | "
        f"Limit respected: "
        f"{maximum_observed <= config['max_neurons']}"
    )

print("\nEXPERIMENT 010B COMPLETED.")
print("Results are preliminary toy-model evidence.")
