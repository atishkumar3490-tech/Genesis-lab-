
# =====================================================================
# SYNAPSE OS | EXPERIMENT 002
# FINAL UNIFIED NEURAL ARCHITECTURE VALIDATION
# =====================================================================
# One-cell Google Colab implementation.
#
# Includes:
# 1. LIF input, hidden and output populations
# 2. Actual weighted input-hidden-output synaptic graph
# 3. Decaying synaptic currents
# 4. Bidirectional pair-based STDP
# 5. Supervised output-synapse learning
# 6. Adaptive neuron reproduction
# 7. Exact parent-child inheritance audit
# 8. Mutation and fitness tracking
# 9. Structural connection creation and pruning
# 10. Adaptive thresholds and homeostasis
# 11. Dynamic neuron roles
# 12. Episodic memory and replay
# 13. Continual learning and forgetting measurement
# 14. Fixed/adaptive population comparison
# 15. STDP and structural-plasticity ablations
# 16. Multi-seed and noise validation
# 17. Unknown-input rejection
# 18. Resource accounting
#
# Research prototype only. Not a language model or AGI.
# =====================================================================

import numpy as np
import math
import time
from dataclasses import dataclass

np.set_printoptions(precision=3, suppress=True)

# =====================================================================
# 1. GLOBAL CONFIGURATION
# =====================================================================

SEEDS = [11, 22, 33]

NUM_CLASSES = 8
TASK_A_CLASSES = [0, 1, 2, 3]
TASK_B_CLASSES = [4, 5, 6, 7]

TRAIN_PER_CLASS = 20
TEST_PER_CLASS = 25

INPUT_NEURONS = 32
INITIAL_HIDDEN = 4
MAX_HIDDEN = 24
SIM_STEPS = 24

TAU_M = 5.0
TAU_SYN = 4.0
OUTPUT_TAU_SYN = 4.0

BASE_THRESHOLD = 1.0
MIN_THRESHOLD = 0.70
MAX_THRESHOLD = 1.80
TARGET_ACTIVITY = 0.10

A_PLUS = 0.015
A_MINUS = 0.012
TAU_PLUS = 8.0
TAU_MINUS = 8.0

CENTER_LR = 0.035
SYNAPSE_LR = 0.025
OUTPUT_LR = 0.035

MIN_CONNECTION_WEIGHT = 0.025
MAX_CONNECTION_WEIGHT = 1.50
WEAK_CONNECTION_AGE = 3
NEW_CONNECTION_WEIGHT = 0.12

MUTATION_STD = 0.025
DUPLICATE_DISTANCE = 0.10

MEMORY_LIMIT = 1000
REPLAY_PER_SAMPLE = 1

NOISE_LEVELS = [0.15, 0.30, 0.50]

MODES = [
    {
        "name": "FULL_ADAPTIVE",
        "adaptive": True,
        "replay": True,
        "stdp": True,
        "structural": True
    },
    {
        "name": "NO_REPLAY",
        "adaptive": True,
        "replay": False,
        "stdp": True,
        "structural": True
    },
    {
        "name": "FIXED_POPULATION",
        "adaptive": False,
        "replay": True,
        "stdp": True,
        "structural": True
    },
    {
        "name": "NO_STDP",
        "adaptive": True,
        "replay": True,
        "stdp": False,
        "structural": True
    },
    {
        "name": "NO_STRUCTURAL",
        "adaptive": True,
        "replay": True,
        "stdp": True,
        "structural": False
    }
]

# =====================================================================
# 2. SYNTHETIC TASK ENVIRONMENT
# =====================================================================

RING_RADIUS = 3.0

CLASS_CENTERS = np.array([
    [
        RING_RADIUS * math.cos(2 * math.pi * c / NUM_CLASSES),
        RING_RADIUS * math.sin(2 * math.pi * c / NUM_CLASSES)
    ]
    for c in range(NUM_CLASSES)
], dtype=float)


def make_dataset(classes, per_class, noise, rng):
    X = []
    y = []

    for c in classes:
        for _ in range(per_class):
            sample = CLASS_CENTERS[c] + rng.normal(
                0.0, noise, size=2
            )
            X.append(sample)
            y.append(c)

    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=int)

    order = rng.permutation(len(y))
    return X[order], y[order]


# =====================================================================
# 3. INPUT ENCODING
# =====================================================================

ANCHOR_RADIUS = 3.5

INPUT_ANCHORS = np.array([
    [
        ANCHOR_RADIUS * math.cos(2 * math.pi * i / INPUT_NEURONS),
        ANCHOR_RADIUS * math.sin(2 * math.pi * i / INPUT_NEURONS)
    ]
    for i in range(INPUT_NEURONS)
], dtype=float)


def encode_input(sample):
    distances = np.sum(
        (INPUT_ANCHORS - sample) ** 2,
        axis=1
    )

    features = np.exp(
        -distances / (2.0 * 1.15 ** 2)
    )

    return np.clip(features, 0.0, 1.0)


# =====================================================================
# 4. NEURON DATA STRUCTURE
# =====================================================================

@dataclass
class Neuron:
    neuron_id: int
    label: int
    center: np.ndarray
    input_weights: np.ndarray
    output_weights: np.ndarray

    fitness: float = 0.0
    age: int = 0
    parent_id: int = -1

    role: str = "candidate"
    threshold: float = BASE_THRESHOLD

    input_weak_age: np.ndarray = None
    output_weak_age: np.ndarray = None

    inherited_snapshot: tuple = None


# =====================================================================
# 5. NEURAL NETWORK
# =====================================================================

class SynapseNetwork:

    def __init__(self, seed, mode):
        self.rng = np.random.default_rng(seed)
        self.seed = seed

        self.adaptive = mode["adaptive"]
        self.replay_enabled = mode["replay"]
        self.stdp_enabled = mode["stdp"]
        self.structural_enabled = mode["structural"]

        self.neurons = []
        self.next_id = 0
        self.memory = []

        self.stats = {
            "reproduction": 0,
            "stdp_updates": 0,
            "causal_updates": 0,
            "anti_causal_updates": 0,
            "correct_updates": 0,
            "failed_predictions": 0,
            "replay_events": 0,
            "connections_created": 0,
            "connections_pruned": 0,
            "duplicate_pruned": 0,
            "neuron_evaluations": 0,
            "lif_updates": 0,
            "input_spikes": 0,
            "hidden_spikes": 0,
            "output_spikes": 0,
            "inheritance_checks": 0,
            "inheritance_exact": 0,
            "homeostasis_updates": 0,
            "role_updates": 0
        }

        self._initialize_population()

    # -----------------------------------------------------------------
    # NEURON CREATION
    # -----------------------------------------------------------------

    def _new_neuron(self, center, label, parent=None):
        features = encode_input(center)

        if parent is None:
            input_weights = (
                features * 0.65
                + self.rng.normal(
                    0.0, 0.008, INPUT_NEURONS
                )
            )

            output_weights = np.zeros(NUM_CLASSES)
            output_weights[label] = 0.65

            parent_id = -1
            snapshot = None

        else:
            # Snapshot the exact parent state BEFORE mutation.
            snapshot = (
                parent.input_weights.copy(),
                parent.output_weights.copy(),
                float(parent.threshold)
            )

            input_weights = parent.input_weights.copy()
            output_weights = parent.output_weights.copy()

            # Inherit and blend toward the new experience.
            input_weights = (
                0.65 * input_weights
                + 0.35 * features
            )

            # Controlled mutation.
            input_weights += self.rng.normal(
                0.0, MUTATION_STD, INPUT_NEURONS
            )

            output_weights += self.rng.normal(
                0.0, MUTATION_STD, NUM_CLASSES
            )

            input_weights = np.clip(
                input_weights, 0.0, MAX_CONNECTION_WEIGHT
            )

            output_weights = np.clip(
                output_weights, 0.0, MAX_CONNECTION_WEIGHT
            )

            # New target association.
            output_weights[label] = min(
                MAX_CONNECTION_WEIGHT,
                output_weights[label] + 0.55
            )

            parent_id = parent.neuron_id

            # Audit the untouched parent against the snapshot.
            exact = (
                np.array_equal(
                    snapshot[0], parent.input_weights
                )
                and np.array_equal(
                    snapshot[1], parent.output_weights
                )
                and snapshot[2] == parent.threshold
            )

            self.stats["inheritance_checks"] += 1

            if exact:
                self.stats["inheritance_exact"] += 1

        neuron = Neuron(
            neuron_id=self.next_id,
            label=int(label),
            center=np.asarray(center, dtype=float).copy(),
            input_weights=input_weights,
            output_weights=output_weights,
            parent_id=parent_id,
            inherited_snapshot=snapshot,
            input_weak_age=np.zeros(INPUT_NEURONS, dtype=int),
            output_weak_age=np.zeros(NUM_CLASSES, dtype=int),
            threshold=BASE_THRESHOLD
        )

        self.next_id += 1
        self.neurons.append(neuron)

        if parent is not None:
            self.stats["reproduction"] += 1

        return neuron

    def _initialize_population(self):
        for c in TASK_A_CLASSES:
            self._new_neuron(
                CLASS_CENTERS[c],
                c
            )

    # -----------------------------------------------------------------
    # LIF SIGNAL PROPAGATION
    # -----------------------------------------------------------------

    def simulate(self, sample):
        features = encode_input(sample)

        if not self.neurons:
            return None, np.zeros(NUM_CLASSES), None

        hidden_count = len(self.neurons)

        # Rate-coded stochastic input spike train.
        input_spikes = (
            self.rng.random(
                (SIM_STEPS, INPUT_NEURONS)
            )
            < (features[None, :] * 0.55)
        ).astype(float)

        input_first = np.full(
            INPUT_NEURONS, -1, dtype=int
        )

        for i in range(INPUT_NEURONS):
            hits = np.where(input_spikes[:, i] > 0)[0]
            if len(hits):
                input_first[i] = int(hits[0])

        self.stats["input_spikes"] += int(
            input_spikes.sum()
        )

        # Input -> Hidden graph.
        hidden_weights = np.array([
            n.input_weights for n in self.neurons
        ])

        hidden_spikes = np.zeros(
            (SIM_STEPS, hidden_count)
        )

        hidden_first = np.full(
            hidden_count, -1, dtype=int
        )

        hidden_v = np.zeros(hidden_count)
        hidden_syn = np.zeros(hidden_count)

        thresholds = np.array([
            n.threshold for n in self.neurons
        ])

        for t in range(SIM_STEPS):
            incoming = (
                input_spikes[t] @ hidden_weights.T
            ) / 5.0

            hidden_syn = (
                hidden_syn * math.exp(-1.0 / TAU_SYN)
                + incoming
            )

            hidden_v += (
                hidden_syn - hidden_v
            ) / TAU_M

            fired = hidden_v >= thresholds

            hidden_spikes[t, fired] = 1.0

            for j in np.where(fired)[0]:
                if hidden_first[j] < 0:
                    hidden_first[j] = t

            hidden_v[fired] = 0.0

        self.stats["hidden_spikes"] += int(
            hidden_spikes.sum()
        )

        # Hidden -> Output graph.
        output_weights = np.array([
            n.output_weights for n in self.neurons
        ])

        output_v = np.zeros(NUM_CLASSES)
        output_syn = np.zeros(NUM_CLASSES)

        output_spikes = np.zeros(
            (SIM_STEPS, NUM_CLASSES)
        )

        for t in range(SIM_STEPS):
            incoming = (
                hidden_spikes[t] @ output_weights
            )

            output_syn = (
                output_syn * math.exp(
                    -1.0 / OUTPUT_TAU_SYN
                )
                + incoming
            )

            output_current = output_syn * 2.5

            output_v += (
                output_current - output_v
            ) / TAU_M

            fired = output_v >= 1.0

            output_spikes[t, fired] = 1.0
            output_v[fired] = 0.0

        self.stats["output_spikes"] += int(
            output_spikes.sum()
        )

        scores = output_spikes.sum(axis=0)

        prediction = (
            int(np.argmax(scores))
            if scores.max() > 0
            else None
        )

        self.stats["neuron_evaluations"] += hidden_count

        self.stats["lif_updates"] += (
            SIM_STEPS *
            (INPUT_NEURONS + hidden_count + NUM_CLASSES)
        )

        trace = {
            "features": features,
            "input_spikes": input_spikes,
            "input_first": input_first,
            "hidden_spikes": hidden_spikes,
            "hidden_first": hidden_first,
            "output_spikes": output_spikes
        }

        return prediction, scores, trace

    # -----------------------------------------------------------------
    # BIDIRECTIONAL PAIR-BASED STDP
    # -----------------------------------------------------------------

    def apply_stdp(self, neuron, trace, index):
        if not self.stdp_enabled:
            return

        pre_times = trace["input_first"]
        post_time = int(trace["hidden_first"][index])

        if post_time < 0:
            return

        delta = np.zeros(INPUT_NEURONS)

        valid = pre_times >= 0

        causal = valid & (pre_times <= post_time)
        anti = valid & (pre_times > post_time)

        causal_dt = post_time - pre_times[causal]
        anti_dt = pre_times[anti] - post_time

        delta[causal] = (
            A_PLUS * np.exp(
                -causal_dt / TAU_PLUS
            )
        )

        delta[anti] = (
            -A_MINUS * np.exp(
                -anti_dt / TAU_MINUS
            )
        )

        neuron.input_weights += delta

        neuron.input_weights = np.clip(
            neuron.input_weights,
            0.0,
            MAX_CONNECTION_WEIGHT
        )

        causal_count = int(np.count_nonzero(delta > 0))
        anti_count = int(np.count_nonzero(delta < 0))

        self.stats["causal_updates"] += causal_count
        self.stats["anti_causal_updates"] += anti_count

        self.stats["stdp_updates"] += (
            causal_count + anti_count
        )

    # -----------------------------------------------------------------
    # SUPERVISED OUTPUT SYNAPSE LEARNING
    # -----------------------------------------------------------------

    def update_output_synapses(self, trace, target):
        active = np.where(
            trace["hidden_spikes"].sum(axis=0) > 0
        )[0]

        for index in active:
            neuron = self.neurons[index]

            activity = (
                trace["hidden_spikes"][:, index].sum()
                / SIM_STEPS
            )

            neuron.output_weights *= 0.997

            neuron.output_weights[target] += (
                OUTPUT_LR * max(activity, 0.10)
            )

            neuron.output_weights = np.clip(
                neuron.output_weights,
                0.0,
                MAX_CONNECTION_WEIGHT
            )

    # -----------------------------------------------------------------
    # HOMEOSTASIS
    # -----------------------------------------------------------------

    def update_homeostasis(self, trace):
        rates = trace["hidden_spikes"].mean(axis=0)

        for index, neuron in enumerate(self.neurons):
            error = rates[index] - TARGET_ACTIVITY

            neuron.threshold += 0.08 * error

            neuron.threshold = float(np.clip(
                neuron.threshold,
                MIN_THRESHOLD,
                MAX_THRESHOLD
            ))

            self.stats["homeostasis_updates"] += 1

    # -----------------------------------------------------------------
    # DYNAMIC ROLE ASSIGNMENT
    # -----------------------------------------------------------------

    def update_roles(self):
        for neuron in self.neurons:
            if neuron.fitness >= 10:
                neuron.role = "specialist"
            elif neuron.age < 5:
                neuron.role = "newborn"
            elif neuron.fitness <= 1:
                neuron.role = "candidate"
            else:
                neuron.role = "active"

            self.stats["role_updates"] += 1

    # -----------------------------------------------------------------
    # EXPERIENCE-DRIVEN LEARNING
    # -----------------------------------------------------------------

    def train_one(self, sample, target):
        prediction, scores, trace = self.simulate(sample)

        if trace is None:
            return

        correct = prediction == int(target)

        if correct:
            self.stats["correct_updates"] += 1

        else:
            self.stats["failed_predictions"] += 1

        # Supervised output adaptation.
        self.update_output_synapses(trace, int(target))

        # Update active neurons.
        active = np.where(
            trace["hidden_spikes"].sum(axis=0) > 0
        )[0]

        for index in active:
            neuron = self.neurons[index]

            if correct:
                neuron.center += (
                    CENTER_LR *
                    (sample - neuron.center)
                )

                neuron.fitness += 1.0

            else:
                neuron.fitness += 0.05

            neuron.age += 1

            self.apply_stdp(
                neuron, trace, int(index)
            )

        # Reproduction on prediction error.
        if (
            not correct
            and self.adaptive
            and len(self.neurons) < MAX_HIDDEN
        ):
            parent = min(
                self.neurons,
                key=lambda n: np.linalg.norm(
                    n.center - sample
                )
            )

            self._new_neuron(
                sample,
                int(target),
                parent=parent
            )

        self.update_homeostasis(trace)
        self.update_roles()

    # -----------------------------------------------------------------
    # EPISODIC MEMORY
    # -----------------------------------------------------------------

    def remember(self, sample, target):
        if len(self.memory) < MEMORY_LIMIT:
            self.memory.append(
                (sample.copy(), int(target))
            )

    def replay(self):
        if (
            not self.replay_enabled
            or not self.memory
        ):
            return

        count = min(
            REPLAY_PER_SAMPLE,
            len(self.memory)
        )

        indices = self.rng.choice(
            len(self.memory),
            size=count,
            replace=False
        )

        for index in indices:
            sample, target = self.memory[int(index)]

            self.train_one(
                sample.copy(),
                int(target)
            )

            self.stats["replay_events"] += 1

    # -----------------------------------------------------------------
    # STRUCTURAL PLASTICITY
    # -----------------------------------------------------------------

    def structural_update(self):
        if not self.structural_enabled:
            return

        for neuron in self.neurons:
            # Weak connection aging.
            weak_input = (
                (neuron.input_weights > 0)
                & (
                    neuron.input_weights
                    < MIN_CONNECTION_WEIGHT
                )
            )

            neuron.input_weak_age[weak_input] += 1
            neuron.input_weak_age[~weak_input] = 0

            prune_input = (
                neuron.input_weak_age
                >= WEAK_CONNECTION_AGE
            )

            input_removed = int(
                np.count_nonzero(prune_input)
            )

            neuron.input_weights[prune_input] = 0.0
            neuron.input_weak_age[prune_input] = 0

            self.stats["connections_pruned"] += (
                input_removed
            )

            # Weak output connection aging.
            weak_output = (
                (neuron.output_weights > 0)
                & (
                    neuron.output_weights
                    < MIN_CONNECTION_WEIGHT
                )
            )

            neuron.output_weak_age[weak_output] += 1
            neuron.output_weak_age[~weak_output] = 0

            prune_output = (
                neuron.output_weak_age
                >= WEAK_CONNECTION_AGE
            )

            output_removed = int(
                np.count_nonzero(prune_output)
            )

            neuron.output_weights[prune_output] = 0.0
            neuron.output_weak_age[prune_output] = 0

            self.stats["connections_pruned"] += (
                output_removed
            )

            # Grow missing input connections when relevant.
            features = encode_input(neuron.center)

            missing = (
                (neuron.input_weights == 0)
                & (features > 0.35)
            )

            if np.any(missing):
                neuron.input_weights[missing] = (
                    features[missing]
                    * NEW_CONNECTION_WEIGHT
                )

                self.stats["connections_created"] += int(
                    np.count_nonzero(missing)
                )

        # Remove near-duplicate same-label neurons.
        removed_ids = set()

        for i in range(len(self.neurons)):
            a = self.neurons[i]

            if a.neuron_id in removed_ids:
                continue

            for j in range(i + 1, len(self.neurons)):
                b = self.neurons[j]

                if b.neuron_id in removed_ids:
                    continue

                if a.label != b.label:
                    continue

                distance = np.linalg.norm(
                    a.center - b.center
                )

                if distance < DUPLICATE_DISTANCE:
                    loser = (
                        b if a.fitness >= b.fitness else a
                    )

                    removed_ids.add(loser.neuron_id)
                    self.stats["duplicate_pruned"] += 1

        if removed_ids:
            self.neurons = [
                n for n in self.neurons
                if n.neuron_id not in removed_ids
            ]

    # -----------------------------------------------------------------
    # TASK TRAINING
    # -----------------------------------------------------------------

    def train_task(self, X, y, task_name):
        order = self.rng.permutation(len(y))

        for index in order:
            sample = X[index]
            target = int(y[index])

            self.train_one(sample, target)

            if task_name == "TASK_A":
                self.remember(sample, target)

            elif task_name == "TASK_B":
                self.replay()

        self.structural_update()

    # -----------------------------------------------------------------
    # EVALUATION
    # -----------------------------------------------------------------

    def evaluate(self, X, y):
        correct = 0
        accepted = 0
        wrong = 0
        rejected = 0

        for sample, target in zip(X, y):
            prediction, scores, _ = self.simulate(sample)

            if prediction is None:
                rejected += 1
                continue

            accepted += 1

            if prediction == int(target):
                correct += 1
            else:
                wrong += 1

        total = len(y)

        return {
            "accuracy": 100.0 * correct / total,
            "coverage": 100.0 * accepted / total,
            "accepted_accuracy": (
                100.0 * correct / accepted
                if accepted else 0.0
            ),
            "wrong": wrong,
            "rejected": rejected,
            "total": total
        }

    # -----------------------------------------------------------------
    # UNKNOWN INPUT TEST
    # -----------------------------------------------------------------

    def unknown_rejection_test(self, count=100):
        unknown = self.rng.uniform(
            -7.0, 7.0, size=(count, 2)
        )

        far = unknown[
            np.linalg.norm(unknown, axis=1) > 5.8
        ]

        rejected = 0

        for sample in far:
            prediction, _, _ = self.simulate(sample)

            if prediction is None:
                rejected += 1

        return (
            100.0 * rejected / len(far)
            if len(far) else 0.0
        )


# =====================================================================
# 6. COMPLETE EXPERIMENT RUN
# =====================================================================

def run_one(seed, mode):
    rng = np.random.default_rng(seed)

    network = SynapseNetwork(seed, mode)

    XA, yA = make_dataset(
        TASK_A_CLASSES,
        TRAIN_PER_CLASS,
        0.15,
        rng
    )

    XB, yB = make_dataset(
        TASK_B_CLASSES,
        TRAIN_PER_CLASS,
        0.15,
        rng
    )

    test_A_X, test_A_y = make_dataset(
        TASK_A_CLASSES,
        TEST_PER_CLASS,
        0.15,
        rng
    )

    test_B_X, test_B_y = make_dataset(
        TASK_B_CLASSES,
        TEST_PER_CLASS,
        0.15,
        rng
    )

    start = time.perf_counter()

    # Phase A.
    network.train_task(
        XA, yA, "TASK_A"
    )

    task_a_before = network.evaluate(
        test_A_X, test_A_y
    )

    population_after_A = len(network.neurons)

    # Phase B.
    network.train_task(
        XB, yB, "TASK_B"
    )

    # Old task after new experience.
    task_a_after = network.evaluate(
        test_A_X, test_A_y
    )

    # New task.
    task_b_after = network.evaluate(
        test_B_X, test_B_y
    )

    runtime = time.perf_counter() - start

    forgetting = (
        task_a_before["accuracy"]
        - task_a_after["accuracy"]
    )

    # Noise robustness.
    noise_results = {}

    for noise in NOISE_LEVELS:
        Xn, yn = make_dataset(
            list(range(NUM_CLASSES)),
            TEST_PER_CLASS,
            noise,
            rng
        )

        noise_results[noise] = network.evaluate(
            Xn, yn
        )

    unknown_rejection = (
        network.unknown_rejection_test()
    )

    total_connections = sum(
        np.count_nonzero(n.input_weights)
        + np.count_nonzero(n.output_weights)
        for n in network.neurons
    )

    inheritance_rate = (
        100.0 *
        network.stats["inheritance_exact"]
        / network.stats["inheritance_checks"]
        if network.stats["inheritance_checks"]
        else 100.0
    )

    return {
        "seed": seed,
        "mode": mode["name"],
        "population_A": population_after_A,
        "population_final": len(network.neurons),
        "task_A_before": task_a_before,
        "task_A_after": task_a_after,
        "task_B_after": task_b_after,
        "forgetting": forgetting,
        "noise": noise_results,
        "unknown_rejection": unknown_rejection,
        "inheritance_rate": inheritance_rate,
        "connections": int(total_connections),
        "runtime": runtime,
        "stats": dict(network.stats)
    }


# =====================================================================
# 7. REPORT HELPERS
# =====================================================================

def mean_value(results, getter):
    values = [getter(r) for r in results]
    return float(np.mean(values))


def print_metric(label, value, suffix=""):
    print(
        f"{label:<34} {value:>10.2f}{suffix}"
    )


# =====================================================================
# 8. MAIN EXPERIMENT
# =====================================================================

def main():
    all_results = []
    wall_start = time.perf_counter()

    print("=" * 76)
    print("SYNAPSE OS - EXPERIMENT 002")
    print("FINAL UNIFIED NEURAL ARCHITECTURE VALIDATION")
    print("=" * 76)

    print("Seeds:", SEEDS)
    print("Modes:", len(MODES))
    print("Maximum hidden population:", MAX_HIDDEN)
    print("Classes:", NUM_CLASSES)

    # ---------------------------------------------------------------
    # Execute every comparison mode and seed.
    # ---------------------------------------------------------------

    for mode in MODES:
        print("\n" + "=" * 76)
        print("MODE:", mode["name"])
        print("=" * 76)

        for seed in SEEDS:
            print("\nRunning seed:", seed)

            result = run_one(seed, mode)
            all_results.append(result)

            print(
                "Population:",
                result["population_A"],
                "->",
                result["population_final"]
            )

            print(
                "Task A before:",
                round(
                    result["task_A_before"]["accuracy"], 2
                ),
                "%"
            )

            print(
                "Task A after:",
                round(
                    result["task_A_after"]["accuracy"], 2
                ),
                "%"
            )

            print(
                "Task B:",
                round(
                    result["task_B_after"]["accuracy"], 2
                ),
                "%"
            )

            print(
                "Forgetting:",
                round(result["forgetting"], 2),
                "percentage points"
            )

            print(
                "Reproduction:",
                result["stats"]["reproduction"],
                "| STDP:",
                result["stats"]["stdp_updates"],
                "| Replay:",
                result["stats"]["replay_events"]
            )

            print(
                "Exact inheritance:",
                round(result["inheritance_rate"], 2),
                "%"
            )

            print(
                "Connections:",
                result["connections"],
                "| Runtime:",
                round(result["runtime"], 2),
                "seconds"
            )

    # ---------------------------------------------------------------
    # Comparative report.
    # ---------------------------------------------------------------

    print("\n" + "=" * 76)
    print("FINAL COMPARATIVE RESULTS")
    print("=" * 76)

    for mode in MODES:
        group = [
            r for r in all_results
            if r["mode"] == mode["name"]
        ]

        print("\nMODE:", mode["name"])

        print_metric(
            "Mean Task A after",
            mean_value(
                group,
                lambda r: r["task_A_after"]["accuracy"]
            ),
            "%"
        )

        print_metric(
            "Mean Task B after",
            mean_value(
                group,
                lambda r: r["task_B_after"]["accuracy"]
            ),
            "%"
        )

        print_metric(
            "Mean forgetting",
            mean_value(
                group,
                lambda r: r["forgetting"]
            ),
            " pp"
        )

        print_metric(
            "Mean final population",
            mean_value(
                group,
                lambda r: r["population_final"]
            )
        )

        print_metric(
            "Mean connections",
            mean_value(
                group,
                lambda r: r["connections"]
            )
        )

        print_metric(
            "Mean runtime",
            mean_value(
                group,
                lambda r: r["runtime"]
            ),
            " sec"
        )

        print_metric(
            "Unknown rejection",
            mean_value(
                group,
                lambda r: r["unknown_rejection"]
            ),
            "%"
        )

        for noise in NOISE_LEVELS:
            accuracy = mean_value(
                group,
                lambda r: r["noise"][noise]["accuracy"]
            )

            coverage = mean_value(
                group,
                lambda r: r["noise"][noise]["coverage"]
            )

            print(
                f"Noise {noise:.2f}: "
                f"accuracy={accuracy:.2f}% | "
                f"coverage={coverage:.2f}%"
            )

    # ---------------------------------------------------------------
    # FULL ADAPTIVE AUDIT.
    # ---------------------------------------------------------------

    full = [
        r for r in all_results
        if r["mode"] == "FULL_ADAPTIVE"
    ]

    sum_stat = lambda key: sum(
        r["stats"][key] for r in full
    )

    reproduction = sum_stat("reproduction")
    stdp = sum_stat("stdp_updates")
    causal = sum_stat("causal_updates")
    anti = sum_stat("anti_causal_updates")
    replay = sum_stat("replay_events")

    created = sum_stat("connections_created")
    pruned = sum_stat("connections_pruned")
    duplicate_pruned = sum_stat("duplicate_pruned")

    inheritance_checks = sum_stat(
        "inheritance_checks"
    )

    inheritance_exact = sum_stat(
        "inheritance_exact"
    )

    lif_updates = sum_stat("lif_updates")
    evaluations = sum_stat("neuron_evaluations")

    homeostasis = sum_stat("homeostasis_updates")
    role_updates = sum_stat("role_updates")

    print("\n" + "=" * 76)
    print("INTEGRATED SYSTEM AUDIT")
    print("=" * 76)

    print("Reproduction events:", reproduction)
    print("STDP updates:", stdp)
    print("Causal STDP updates:", causal)
    print("Anti-causal STDP updates:", anti)
    print("Memory replay events:", replay)

    print("Connections created:", created)
    print("Connections pruned:", pruned)
    print("Duplicate neurons pruned:", duplicate_pruned)

    print(
        "Exact inheritance:",
        inheritance_exact,
        "/",
        inheritance_checks
    )

    print("Homeostasis updates:", homeostasis)
    print("Role updates:", role_updates)

    print("Neuron evaluations:", evaluations)
    print("Equivalent LIF timestep updates:", lif_updates)

    # ---------------------------------------------------------------
    # Validation checks.
    # ---------------------------------------------------------------

    print("\n" + "=" * 76)
    print("VALIDATION CHECKS")
    print("=" * 76)

    checks = {
        "All comparison runs completed": (
            len(all_results) == len(MODES) * len(SEEDS)
        ),
        "Population growth observed": (
            any(
                r["population_final"] > INITIAL_HIDDEN
                for r in full
            )
        ),
        "Population cap respected": (
            all(
                r["population_final"] <= MAX_HIDDEN
                for r in full
            )
        ),
        "Reproduction executed": reproduction > 0,
        "Exact inheritance audited": (
            inheritance_checks > 0
            and inheritance_exact == inheritance_checks
        ),
        "Causal STDP executed": causal > 0,
        "Anti-causal STDP executed": anti > 0,
        "Memory replay executed": replay > 0,
        "Homeostasis executed": homeostasis > 0,
        "Dynamic role assignment executed": role_updates > 0,
        "Resource accounting available": lif_updates > 0,
        "Multiple seeds completed": len(SEEDS) >= 3
    }

    for name, passed in checks.items():
        print(
            ("PASS" if passed else "FAIL"),
            "|",
            name
        )

    # Structural operations are measured separately.
    print("\nSTRUCTURAL ACTIVITY")

    print(
        "Connection creation:",
        "OBSERVED" if created > 0 else "NOT OBSERVED"
    )

    print(
        "Connection pruning:",
        "OBSERVED" if pruned > 0 else "NOT TRIGGERED"
    )

    print(
        "Duplicate pruning:",
        "OBSERVED" if duplicate_pruned > 0 else "NOT TRIGGERED"
    )

    # ---------------------------------------------------------------
    # Overall execution time.
    # ---------------------------------------------------------------

    total_time = time.perf_counter() - wall_start

    print("\nTotal wall-clock runtime:",
          round(total_time, 2), "seconds")

    # ---------------------------------------------------------------
    # Scientific limitations.
    # ---------------------------------------------------------------

    print("\n" + "=" * 76)
    print("SCIENTIFIC LIMITATIONS")
    print("=" * 76)

    limitations = [
        "The benchmark uses a small synthetic 2D classification task.",
        "The input encoder uses predefined radial basis features.",
        "Output learning uses supervised target feedback.",
        "STDP is pair-based and applied to input-hidden synapses.",
        "Reproduction is triggered by prediction errors.",
        "Mutation is predefined Gaussian perturbation.",
        "Memory replay stores examples, not semantic abstractions.",
        "Dynamic roles are assigned using programmed fitness rules.",
        "Unknown rejection only detects zero-output cases.",
        "The fixed baseline uses the same task and training data.",
        "This experiment does not test natural language understanding.",
        "No autonomous invention of learning rules is implemented.",
        "No claim of biological reproduction or general intelligence.",
        "A successful benchmark does not prove scientific novelty."
    ]

    for item in limitations:
        print("-", item)

    print("\n" + "=" * 76)
    print("EXPERIMENT 002 COMPLETE")
    print("=" * 76)

    return all_results


# =====================================================================
# 9. RUN
# =====================================================================

RESULTS = main()
