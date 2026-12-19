
import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)

print("=" * 55)
print("SYNAPSE OS — EXPERIMENT 009")
print("CONTINUAL LEARNING & CATASTROPHIC FORGETTING")
print("=" * 55)

# ==========================================
# PHASE 1: NETWORK INITIALIZATION
# ==========================================

# 3 input neurons and 2 output neurons
weights = np.zeros((3, 2))

learning_rate = 0.15

# Task A:
# A -> Output 0
# B -> Output 1

task_A = [
    (0, 0),
    (1, 1)
]

# Task B:
# C -> Output 0
# A -> Output 1

task_B = [
    (2, 0),
    (0, 1)
]

def predict(input_neuron, current_weights):
    scores = current_weights[input_neuron]
    return int(np.argmax(scores))

def train_task(task, current_weights, epochs=30):
    for epoch in range(epochs):
        for input_neuron, target in task:

            prediction = predict(
                input_neuron,
                current_weights
            )

            if prediction != target:
                current_weights[input_neuron, target] += learning_rate

                # Reduce the incorrect output weight
                current_weights[input_neuron, prediction] -= learning_rate

    return current_weights

def evaluate(task, current_weights):
    correct = 0

    for input_neuron, target in task:
        prediction = predict(
            input_neuron,
            current_weights
        )

        if prediction == target:
            correct += 1

    return (correct / len(task)) * 100

# ==========================================
# PHASE 2: LEARN TASK A
# ==========================================

print("\nPHASE 2: LEARNING TASK A")

weights = train_task(task_A, weights)

task_A_before = evaluate(task_A, weights)

print("Task A accuracy:", task_A_before, "%")
print("Weights after Task A:")
print(weights)

# ==========================================
# PHASE 3: LEARN TASK B
# ==========================================

print("\nPHASE 3: LEARNING TASK B")

weights = train_task(task_B, weights)

task_B_after = evaluate(task_B, weights)
task_A_after = evaluate(task_A, weights)

print("Task B accuracy:", task_B_after, "%")
print("Task A accuracy after Task B:", task_A_after, "%")

print("\nWeights after Task B:")
print(weights)

# ==========================================
# PHASE 4: FORGETTING ANALYSIS
# ==========================================

forgetting = task_A_before - task_A_after

print("\n" + "=" * 55)
print("FINAL RESEARCH RESULTS")
print("=" * 55)

print("Task A before new learning:", task_A_before, "%")
print("Task A after new learning:", task_A_after, "%")
print("Task B after new learning:", task_B_after, "%")
print("Forgetting amount:", forgetting, "percentage points")

if forgetting > 0:
    print("\nRESULT: Earlier task performance decreased.")
elif forgetting == 0:
    print("\nRESULT: No forgetting detected in this test.")
else:
    print("\nRESULT: Earlier task performance improved.")

# ==========================================
# PHASE 5: VISUAL COMPARISON
# ==========================================

labels = [
    "Task A\nBefore B",
    "Task A\nAfter B",
    "Task B\nAfter Learning"
]

values = [
    task_A_before,
    task_A_after,
    task_B_after
]

plt.figure(figsize=(9, 5))
plt.bar(labels, values)
plt.ylim(0, 110)
plt.ylabel("Accuracy (%)")
plt.title("SYNAPSE OS — Continual Learning Experiment")
plt.grid(axis="y", alpha=0.3)
plt.show()

print("\nEXPERIMENT 009 COMPLETED")
