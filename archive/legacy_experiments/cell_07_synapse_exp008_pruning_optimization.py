
import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# SYNAPSE OS
# EXPERIMENT 008
# CONNECTION REMOVAL & NETWORK OPTIMIZATION
# ============================================================

np.random.seed(42)

# ---------------- SETTINGS ----------------

INPUT_NEURONS = 3
OUTPUT_NEURONS = 2

INITIAL_USEFUL_WEIGHT = 0.80
INITIAL_WEAK_WEIGHT = 0.10

LEARNING_RATE = 0.02

PRUNE_THRESHOLD = 0.15
OBSERVATIONS_REQUIRED = 5

TRAINING_REPETITIONS = 30

# ---------------- INPUT PATTERNS ----------------

PATTERNS = {
    "A": (np.array([1, 0, 0]), 0),
    "B": (np.array([0, 1, 0]), 1),
    "C": (np.array([0, 0, 1]), 1)
}

# ---------------- NETWORK CLASS ----------------

class NeuralNetwork:

    def __init__(self, name, learning=False, pruning=False):

        self.name = name
        self.learning = learning
        self.pruning = pruning

        # Six initial connections:
        # Three useful connections
        # Three deliberately weak connections

        self.connections = np.ones(
            (INPUT_NEURONS, OUTPUT_NEURONS),
            dtype=bool
        )

        self.weights = np.array([
            [INITIAL_USEFUL_WEIGHT, INITIAL_WEAK_WEIGHT],
            [INITIAL_WEAK_WEIGHT, INITIAL_USEFUL_WEIGHT],
            [INITIAL_WEAK_WEIGHT, INITIAL_USEFUL_WEIGHT]
        ], dtype=float)

        # Count repeated low-strength observations
        self.low_strength_counter = np.zeros(
            (INPUT_NEURONS, OUTPUT_NEURONS),
            dtype=int
        )

        self.removed_connections = []

        self.connection_history = []

        self.accuracy_history = []

    # ---------------- FORWARD PROCESSING ----------------

    def process(self, input_spikes):

        output_potential = np.zeros(OUTPUT_NEURONS)

        for i in range(INPUT_NEURONS):

            if input_spikes[i] == 1:

                for j in range(OUTPUT_NEURONS):

                    if self.connections[i, j]:

                        output_potential[j] += self.weights[i, j]

        prediction = int(np.argmax(output_potential))

        return prediction, output_potential

    # ---------------- LEARNING ----------------

    def learn(self, input_spikes, target, prediction):

        if not self.learning:
            return

        for i in range(INPUT_NEURONS):

            if input_spikes[i] != 1:
                continue

            # Strengthen correct pathway
            if self.connections[i, target]:

                self.weights[i, target] += LEARNING_RATE

            # Weaken competing pathway
            if (
                prediction != target
                and self.connections[i, prediction]
            ):

                self.weights[i, prediction] -= LEARNING_RATE

        self.weights = np.clip(
            self.weights,
            0.0,
            1.0
        )

    # ---------------- STRUCTURAL PRUNING ----------------

    def prune_connections(self, input_spikes):

        if not self.pruning:
            return

        for i in range(INPUT_NEURONS):

            if input_spikes[i] != 1:
                continue

            for j in range(OUTPUT_NEURONS):

                if not self.connections[i, j]:
                    continue

                # Monitor weak connections
                if self.weights[i, j] <= PRUNE_THRESHOLD:

                    self.low_strength_counter[i, j] += 1

                else:

                    self.low_strength_counter[i, j] = 0

                # Remove only after repeated observations
                if (
                    self.low_strength_counter[i, j]
                    >= OBSERVATIONS_REQUIRED
                ):

                    self.connections[i, j] = False

                    self.removed_connections.append((i, j))

                    print(
                        f"\n[CONNECTION REMOVED] "
                        f"{self.name}: "
                        f"Input {i} -> Output {j}"
                    )

    # ---------------- TRAINING ----------------

    def train(self, repetitions):

        training_data = []

        for _ in range(repetitions):

            for pattern_name in PATTERNS:

                training_data.append(pattern_name)

        np.random.shuffle(training_data)

        for pattern_name in training_data:

            input_spikes, target = PATTERNS[pattern_name]

            prediction, _ = self.process(input_spikes)

            self.learn(
                input_spikes,
                target,
                prediction
            )

            self.prune_connections(input_spikes)

            self.connection_history.append(
                int(np.sum(self.connections))
            )

    # ---------------- TESTING ----------------

    def evaluate(self):

        correct = 0

        results = []

        for name, (input_spikes, target) in PATTERNS.items():

            prediction, potential = self.process(input_spikes)

            is_correct = prediction == target

            if is_correct:
                correct += 1

            results.append({
                "pattern": name,
                "target": target,
                "prediction": prediction,
                "correct": is_correct
            })

        accuracy = correct / len(PATTERNS)

        return accuracy, results


# ---------------- CREATE NETWORKS ----------------

fixed_network = NeuralNetwork(
    "FIXED NETWORK",
    learning=False,
    pruning=False
)

weight_network = NeuralNetwork(
    "WEIGHT ADAPTIVE NETWORK",
    learning=True,
    pruning=False
)

structural_network = NeuralNetwork(
    "STRUCTURAL ADAPTIVE NETWORK",
    learning=True,
    pruning=True
)

networks = [
    fixed_network,
    weight_network,
    structural_network
]

# ---------------- INITIAL STRUCTURE ----------------

print("\n========================================")
print("INITIAL NETWORK STRUCTURE")
print("========================================")

for network in networks:

    print(
        network.name,
        "| Connections:",
        int(np.sum(network.connections))
    )

# ---------------- TRAINING ----------------

print("\n========================================")
print("PHASE 1: NETWORK TRAINING")
print("========================================")

for network in networks:

    print("\nTraining:", network.name)

    network.train(TRAINING_REPETITIONS)

# ---------------- FINAL TESTING ----------------

print("\n========================================")
print("PHASE 2: FINAL PERFORMANCE")
print("========================================")

results = {}

for network in networks:

    accuracy, details = network.evaluate()

    results[network.name] = accuracy

    print("\n", network.name)

    print(
        "Accuracy:",
        round(accuracy * 100, 2),
        "%"
    )

    print(
        "Initial Connections: 6"
    )

    print(
        "Remaining Connections:",
        int(np.sum(network.connections))
    )

    print(
        "Removed Connections:",
        len(network.removed_connections)
    )

    print("Pattern Results:")

    for item in details:

        print(
            item["pattern"],
            "| Target:", item["target"],
            "| Predicted:", item["prediction"],
            "| Correct:", item["correct"]
        )

# ---------------- CONNECTION COMPARISON ----------------

print("\n========================================")
print("PHASE 3: CONNECTION COMPARISON")
print("========================================")

for network in networks:

    print("\n", network.name)

    print(network.connections.astype(int))

    print("Final weights:")

    print(np.round(network.weights, 3))

# ---------------- PERFORMANCE COMPARISON ----------------

print("\n========================================")
print("FINAL RESEARCH COMPARISON")
print("========================================")

for network in networks:

    accuracy = results[network.name]

    remaining = int(np.sum(network.connections))

    print(
        network.name,
        "| Accuracy:", round(accuracy * 100, 2), "%",
        "| Connections:", remaining
    )

# ---------------- VISUALIZATION ----------------

fig, axes = plt.subplots(1, 3, figsize=(14, 5))

for ax, network in zip(axes, networks):

    ax.imshow(
        network.connections.astype(int),
        vmin=0,
        vmax=1
    )

    ax.set_title(network.name)

    ax.set_xlabel("Output Neurons")

    ax.set_ylabel("Input Neurons")

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1, 2])

    ax.set_xticklabels(["Output 0", "Output 1"])
    ax.set_yticklabels(["Input A", "Input B", "Input C"])

    for i in range(INPUT_NEURONS):

        for j in range(OUTPUT_NEURONS):

            label = (
                "ACTIVE"
                if network.connections[i, j]
                else "REMOVED"
            )

            ax.text(
                j,
                i,
                label,
                ha="center",
                va="center",
                fontsize=7
            )

plt.tight_layout()
plt.show()

# ---------------- CONNECTION HISTORY ----------------

plt.figure(figsize=(11, 5))

for network in networks:

    if network.connection_history:

        plt.plot(
            network.connection_history,
            label=network.name
        )

plt.title("Connection Count During Training")

plt.xlabel("Training Event")

plt.ylabel("Active Connections")

plt.legend()

plt.grid(True)

plt.tight_layout()

plt.show()

print("\nEXPERIMENT 008 COMPLETED.")
