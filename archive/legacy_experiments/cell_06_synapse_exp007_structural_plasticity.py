
import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# SYNAPSE OS
# EXPERIMENT 007
# ADAPTIVE STRUCTURAL PLASTICITY
# ============================================================

np.random.seed(42)

# ---------------- EXPERIMENT SETTINGS ----------------

LEARNING_RATE = 0.05

INITIAL_WEIGHT = 0.80

NEW_CONNECTION_WEIGHT = 0.65

ERRORS_REQUIRED_FOR_NEW_CONNECTION = 3

TRAINING_REPETITIONS = 30

# Three input neurons, two output neurons
INPUT_NEURONS = 3
OUTPUT_NEURONS = 2

# ---------------- INPUT PATTERNS ----------------

# Input A -> Output 0
# Input B -> Output 1
# Input C -> Output 1 (new task)

PATTERNS = {
    "A": (np.array([1, 0, 0]), 0),
    "B": (np.array([0, 1, 0]), 1),
    "C": (np.array([0, 0, 1]), 1)
}

OLD_TASK = ["A", "B"]

NEW_TASK = ["A", "B", "C"]


# ---------------- NETWORK CLASS ----------------

class NeuralNetwork:

    def __init__(self, name, learning=False,
                 structural=False):

        self.name = name
        self.learning = learning
        self.structural = structural

        # Connection weights
        self.weights = np.zeros(
            (INPUT_NEURONS, OUTPUT_NEURONS)
        )

        # Existing connections
        self.connections = np.zeros(
            (INPUT_NEURONS, OUTPUT_NEURONS),
            dtype=bool
        )

        # Initial network structure:
        # A -> Output 0
        # B -> Output 1
        # C has no connection

        self.connections[0, 0] = True
        self.connections[1, 1] = True

        self.weights[0, 0] = INITIAL_WEIGHT
        self.weights[1, 1] = INITIAL_WEIGHT

        # Track repeated errors for missing connections
        self.error_counter = {}

        self.new_connections = []

        self.performance_history = []


    # ---------------- FORWARD PROCESSING ----------------

    def process(self, input_spikes):

        # Input spikes are integrated through
        # the available synaptic connections.

        membrane_potential = np.zeros(OUTPUT_NEURONS)

        for input_index in range(INPUT_NEURONS):

            if input_spikes[input_index] == 1:

                for output_index in range(OUTPUT_NEURONS):

                    if self.connections[
                        input_index, output_index
                    ]:

                        membrane_potential[output_index] += (
                            self.weights[
                                input_index, output_index
                            ]
                        )

        # Winner-take-all output:
        # The output neuron with the highest
        # membrane potential produces a spike.

        output_spikes = np.zeros(
            OUTPUT_NEURONS,
            dtype=int
        )

        predicted_output = int(
            np.argmax(membrane_potential)
        )

        output_spikes[predicted_output] = 1

        return predicted_output, membrane_potential


    # ---------------- LEARNING ----------------

    def learn(self, input_spikes, target, prediction):

        if not self.learning:
            return

        if prediction == target:
            return

        active_inputs = np.where(input_spikes == 1)[0]

        for input_index in active_inputs:

            target_connection_exists = (
                self.connections[input_index, target]
            )

            # Structural adaptation:
            # Track repeated errors caused by missing
            # connections to the desired output.

            if (
                self.structural
                and not target_connection_exists
            ):

                key = (input_index, target)

                self.error_counter[key] = (
                    self.error_counter.get(key, 0) + 1
                )

                # Create a new connection only after
                # repeated errors.

                if (
                    self.error_counter[key]
                    >= ERRORS_REQUIRED_FOR_NEW_CONNECTION
                ):

                    self.connections[
                        input_index, target
                    ] = True

                    self.weights[
                        input_index, target
                    ] = NEW_CONNECTION_WEIGHT

                    self.new_connections.append(
                        (input_index, target)
                    )

                    print(
                        f"\n[NEW CONNECTION] "
                        f"{self.name}: "
                        f"Input {input_index} -> "
                        f"Output {target}"
                    )

            # Update existing target connection
            if self.connections[input_index, target]:

                self.weights[
                    input_index, target
                ] += LEARNING_RATE

            # Weaken the connection to the incorrect output
            if self.connections[input_index, prediction]:

                self.weights[
                    input_index, prediction
                ] -= LEARNING_RATE

            # Keep weights within safe mathematical bounds
            self.weights = np.clip(
                self.weights,
                0.0,
                1.0
            )


    # ---------------- TRAINING ----------------

    def train(self, task_names, repetitions):

        training_data = []

        for _ in range(repetitions):

            for name in task_names:

                training_data.append(name)

        np.random.shuffle(training_data)

        for name in training_data:

            input_spikes, target = PATTERNS[name]

            prediction, _ = self.process(input_spikes)

            self.learn(
                input_spikes,
                target,
                prediction
            )


    # ---------------- TESTING ----------------

    def evaluate(self, task_names):

        correct = 0

        results = []

        for name in task_names:

            input_spikes, target = PATTERNS[name]

            prediction, potentials = self.process(
                input_spikes
            )

            is_correct = prediction == target

            if is_correct:
                correct += 1

            results.append({
                "pattern": name,
                "target": target,
                "prediction": prediction,
                "correct": is_correct
            })

        accuracy = correct / len(task_names)

        return accuracy, results


# ---------------- CREATE THREE NETWORKS ----------------

fixed = NeuralNetwork(
    "FIXED NETWORK",
    learning=False,
    structural=False
)

weight_adaptive = NeuralNetwork(
    "WEIGHT ADAPTIVE NETWORK",
    learning=True,
    structural=False
)

structural_adaptive = NeuralNetwork(
    "STRUCTURAL ADAPTIVE NETWORK",
    learning=True,
    structural=True
)


# ---------------- PHASE 1: INITIAL LEARNING ----------------

print("\n==========================================")
print("PHASE 1: INITIAL TASK LEARNING")
print("==========================================")

for network in [
    fixed,
    weight_adaptive,
    structural_adaptive
]:

    network.train(
        OLD_TASK,
        TRAINING_REPETITIONS
    )

    accuracy, _ = network.evaluate(OLD_TASK)

    print(
        network.name,
        "| Old Task Accuracy:",
        round(accuracy * 100, 2),
        "%"
    )


# ---------------- PHASE 2: NEW TASK ----------------

print("\n==========================================")
print("PHASE 2: INTRODUCING NEW PATTERN")
print("==========================================")

for network in [
    fixed,
    weight_adaptive,
    structural_adaptive
]:

    print("\nTraining:", network.name)

    network.train(
        NEW_TASK,
        TRAINING_REPETITIONS
    )


# ---------------- PHASE 3: FINAL TESTING ----------------

print("\n==========================================")
print("PHASE 3: FINAL PERFORMANCE")
print("==========================================")

networks = [
    fixed,
    weight_adaptive,
    structural_adaptive
]

final_results = {}

for network in networks:

    old_accuracy, old_details = network.evaluate(
        OLD_TASK
    )

    new_accuracy, new_details = network.evaluate(
        NEW_TASK
    )

    final_results[network.name] = {
        "old": old_accuracy,
        "new": new_accuracy
    }

    print("\n", network.name)

    print(
        "Old Task Accuracy:",
        round(old_accuracy * 100, 2),
        "%"
    )

    print(
        "New Task Accuracy:",
        round(new_accuracy * 100, 2),
        "%"
    )

    print(
        "Active Neurons:",
        INPUT_NEURONS + OUTPUT_NEURONS
    )

    print(
        "Active Connections:",
        int(np.sum(network.connections))
    )

    print(
        "New Connections Created:",
        len(network.new_connections)
    )

    print("Pattern Details:")

    for result in new_details:

        print(
            result["pattern"],
            "| Target:",
            result["target"],
            "| Predicted:",
            result["prediction"],
            "| Correct:",
            result["correct"]
        )


# ---------------- FINAL COMPARISON ----------------

print("\n==========================================")
print("FINAL RESEARCH COMPARISON")
print("==========================================")

for name, result in final_results.items():

    print(
        name,
        "| Old:",
        round(result["old"] * 100, 2),
        "%",
        "| New:",
        round(result["new"] * 100, 2),
        "%"
    )


# ---------------- CONNECTION STRUCTURE ----------------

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
                "CONNECTED"
                if network.connections[i, j]
                else "EMPTY"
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


# ---------------- PERFORMANCE GRAPH ----------------

names = [network.name for network in networks]

old_scores = [
    final_results[name]["old"] * 100
    for name in names
]

new_scores = [
    final_results[name]["new"] * 100
    for name in names
]

x = np.arange(len(names))

width = 0.35

plt.figure(figsize=(11, 6))

plt.bar(
    x - width / 2,
    old_scores,
    width,
    label="Old Task"
)

plt.bar(
    x + width / 2,
    new_scores,
    width,
    label="New Task"
)

plt.xticks(
    x,
    ["Fixed", "Weight Adaptive", "Structural Adaptive"],
    rotation=10
)

plt.ylabel("Accuracy (%)")

plt.title("Experiment 007 — Network Comparison")

plt.ylim(0, 110)

plt.legend()

plt.grid(axis="y")

plt.tight_layout()

plt.show()


print("\nEXPERIMENT 007 COMPLETED.")
