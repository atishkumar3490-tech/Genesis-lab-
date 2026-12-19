
import numpy as np

# ============================================================
# SYNAPSE OS — EXPERIMENT 010
# DYNAMIC NEURAL POPULATION GROWTH
# Version 1: LIF-based prototype network
# ============================================================

np.random.seed(42)

# -----------------------------
# EXPERIMENT SETTINGS
# -----------------------------

INITIAL_NEURONS = 2
DYNAMIC_MAX_NEURONS = 8
RESOURCE_MAX_NEURONS = 4

GROWTH_ERROR_THRESHOLD = 3

LIF_TAU = 10.0
LIF_THRESHOLD = 1.0
LIF_STEPS = 30

RECOGNITION_RADIUS = 1.0

# -----------------------------
# TASK DATA
# Four separate input classes
# -----------------------------

centers = {
    0: np.array([-2.0, 0.0]),
    1: np.array([ 2.0, 0.0]),
    2: np.array([ 0.0, 2.0]),
    3: np.array([ 0.0,-2.0])
}

training_data = []
testing_data = []

for label, center in centers.items():

    for _ in range(15):
        training_data.append(
            (center + np.random.normal(0, 0.12, 2), label)
        )

    for _ in range(10):
        testing_data.append(
            (center + np.random.normal(0, 0.12, 2), label)
        )

# Same task order for all systems
np.random.shuffle(training_data)
np.random.shuffle(testing_data)

# -----------------------------
# LIF NEURON MODEL
# -----------------------------

def lif_spike_count(current):

    voltage = 0.0
    spike_count = 0

    for _ in range(LIF_STEPS):

        voltage += (
            (-voltage + current) / LIF_TAU
        )

        if voltage >= LIF_THRESHOLD:
            spike_count += 1
            voltage = 0.0

    return spike_count


# -----------------------------
# NEURAL POPULATION
# -----------------------------

class NeuralPopulation:

    def __init__(self, name, growth_enabled, max_neurons):

        self.name = name
        self.growth_enabled = growth_enabled
        self.max_neurons = max_neurons

        self.neurons = []
        self.error_counts = {i: 0 for i in centers}
        self.pending_inputs = {i: [] for i in centers}

        self.growth_events = 0
        self.total_neuron_evaluations = 0

        # Two initial neurons
        for label in [0, 1]:
            self.create_neuron(centers[label], label)

    def create_neuron(self, prototype, label):

        self.neurons.append({
            "prototype": np.array(prototype, dtype=float),
            "label": label
        })

    # -------------------------
    # Network prediction
    # -------------------------

    def predict(self, input_vector):

        best_label = None
        best_spikes = 0

        for neuron in self.neurons:

            distance = np.linalg.norm(
                input_vector - neuron["prototype"]
            )

            similarity = max(
                0.0,
                1.0 - distance / RECOGNITION_RADIUS
            )

            current = 1.5 * similarity

            spikes = lif_spike_count(current)

            self.total_neuron_evaluations += 1

            if spikes > best_spikes:
                best_spikes = spikes
                best_label = neuron["label"]

        return best_label

    # -------------------------
    # Growth mechanism
    # -------------------------

    def observe_training_input(self, input_vector, true_label):

        prediction = self.predict(input_vector)

        if prediction == true_label:
            return

        if not self.growth_enabled:
            return

        self.error_counts[true_label] += 1

        self.pending_inputs[true_label].append(
            np.array(input_vector)
        )

        if (
            self.error_counts[true_label]
            >= GROWTH_ERROR_THRESHOLD
            and len(self.neurons) < self.max_neurons
        ):

            # Create a new neuron from recent inputs
            recent = self.pending_inputs[true_label][-3:]

            new_prototype = np.mean(recent, axis=0)

            self.create_neuron(new_prototype, true_label)

            self.growth_events += 1

            # Reset trigger after successful creation
            self.error_counts[true_label] = 0
            self.pending_inputs[true_label] = []

    # -------------------------
    # Training
    # -------------------------

    def train(self, data):

        for input_vector, label in data:
            self.observe_training_input(input_vector, label)

    # -------------------------
    # Evaluation
    # -------------------------

    def evaluate(self, data):

        correct = 0

        for input_vector, true_label in data:

            prediction = self.predict(input_vector)

            if prediction == true_label:
                correct += 1

        accuracy = correct / len(data) * 100

        return accuracy


# ============================================================
# CREATE THREE EXPERIMENTAL SYSTEMS
# ============================================================

fixed = NeuralPopulation(
    name="Fixed Population",
    growth_enabled=False,
    max_neurons=INITIAL_NEURONS
)

dynamic = NeuralPopulation(
    name="Dynamic Population",
    growth_enabled=True,
    max_neurons=DYNAMIC_MAX_NEURONS
)

resource_aware = NeuralPopulation(
    name="Resource-Aware Population",
    growth_enabled=True,
    max_neurons=RESOURCE_MAX_NEURONS
)

systems = [fixed, dynamic, resource_aware]

# ============================================================
# TRAIN ALL SYSTEMS
# ============================================================

print("=" * 60)
print("SYNAPSE OS — EXPERIMENT 010")
print("DYNAMIC NEURAL POPULATION GROWTH")
print("=" * 60)

for system in systems:
    system.train(training_data)

# ============================================================
# EVALUATE ALL SYSTEMS
# ============================================================

print("\nPHASE 1: PERFORMANCE RESULTS")
print("-" * 60)

results = {}

for system in systems:

    accuracy = system.evaluate(testing_data)

    results[system.name] = accuracy

    print(f"\n{system.name}")
    print(f"Accuracy: {accuracy:.2f}%")
    print(f"Final neurons: {len(system.neurons)}")
    print(f"Growth events: {system.growth_events}")
    print(
        f"Neuron evaluations: "
        f"{system.total_neuron_evaluations}"
    )

# ============================================================
# RESOURCE COMPARISON
# ============================================================

print("\n" + "=" * 60)
print("PHASE 2: POPULATION COMPARISON")
print("=" * 60)

for system in systems:

    print(
        f"{system.name:25s} | "
        f"Neurons: {len(system.neurons):2d} | "
        f"Growth: {system.growth_events:2d} | "
        f"Evaluations: {system.total_neuron_evaluations}"
    )

# ============================================================
# FINAL COMPARISON
# ============================================================

print("\n" + "=" * 60)
print("PHASE 3: FINAL RESULT")
print("=" * 60)

print(
    "Dynamic vs Fixed accuracy difference:",
    f"{results['Dynamic Population'] - results['Fixed Population']:+.2f}%"
)

print(
    "Resource-Aware vs Fixed accuracy difference:",
    f"{results['Resource-Aware Population'] - results['Fixed Population']:+.2f}%"
)

print("\nExperiment completed.")
print("Remember: this is a controlled toy simulation,")
print("not proof of autonomous intelligence.")
