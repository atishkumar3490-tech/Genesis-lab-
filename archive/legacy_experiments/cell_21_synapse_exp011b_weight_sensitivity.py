
import math

print("=" * 65)
print("SYNAPSE OS - EXPERIMENT 011B")
print("SYNAPTIC WEIGHT SENSITIVITY & PROPAGATION")
print("=" * 65)

# Configuration
TAU_M = 20.0
TAU_SYN = 5.0
THRESHOLD = 1.0
RESET = 0.0
DT = 1.0
TOTAL_TIME = 160

DECAY_M = math.exp(-DT / TAU_M)
DECAY_SYN = math.exp(-DT / TAU_SYN)

WEIGHTS = [1, 2, 3, 4, 5, 6, 8, 10]


def run_network(weight):

    voltage = [RESET, RESET, RESET]
    synaptic_current = [0.0, 0.0, 0.0]

    names = ["A", "B", "C"]

    spikes = {
        "A": [],
        "B": [],
        "C": []
    }

    events = [[], [], []]

    for step in range(TOTAL_TIME):

        time = step * DT

        external = 1.5 if 10 <= time < 60 else 0.0

        # Synaptic current decay
        for i in range(3):
            synaptic_current[i] *= DECAY_SYN

        # Deliver scheduled signals
        for i in range(3):

            remaining = []

            for delivery, signal in events[i]:

                if delivery <= step:
                    synaptic_current[i] += signal
                else:
                    remaining.append((delivery, signal))

            events[i] = remaining

        # Neuron updates
        for i in range(3):

            input_current = (
                external if i == 0 else 0.0
            )

            total_current = (
                input_current + synaptic_current[i]
            )

            voltage[i] = (
                total_current
                + (voltage[i] - total_current) * DECAY_M
            )

            if voltage[i] >= THRESHOLD:

                spikes[names[i]].append(time)
                voltage[i] = RESET

                # Schedule next neuron
                if i < 2:
                    events[i + 1].append(
                        (step + 1, weight)
                    )

    return spikes


# Run weight sweep
results = {}

print("\nWEIGHT SWEEP")
print("-" * 65)
print(
    f"{'Weight':<10}{'A spikes':<12}"
    f"{'B spikes':<12}{'C spikes':<12}{'Propagation'}"
)

for weight in WEIGHTS:

    result = run_network(weight)
    results[weight] = result

    a = len(result["A"])
    b = len(result["B"])
    c = len(result["C"])

    propagation = (
        "FULL" if a > 0 and b > 0 and c > 0
        else "PARTIAL" if b > 0 or c > 0
        else "NONE"
    )

    print(
        f"{weight:<10}{a:<12}{b:<12}"
        f"{c:<12}{propagation}"
    )


# Detailed first-spike timing
print("\nFIRST SPIKE TIMING")
print("-" * 65)

for weight in WEIGHTS:

    r = results[weight]

    print("\nWeight:", weight)

    for neuron in ["A", "B", "C"]:
        print(neuron, ":", r[neuron][:3])

    if r["A"] and r["B"] and r["C"]:

        delay_ab = r["B"][0] - r["A"][0]
        delay_bc = r["C"][0] - r["B"][0]

        print("A -> B delay:", delay_ab)
        print("B -> C delay:", delay_bc)


# Validation
print("\nVALIDATION")
print("-" * 65)

for weight in WEIGHTS:

    r = results[weight]

    valid = (
        len(r["A"]) > 0
        and len(r["B"]) > 0
        and len(r["C"]) > 0
    )

    print(
        "Weight:", weight,
        "| Full propagation:", valid
    )

print("\nEXPERIMENT 011B COMPLETE")
print("Weights were fixed during each individual run.")
print("No STDP or autonomous learning.")
print("No structural modification.")
print("=" * 65)
