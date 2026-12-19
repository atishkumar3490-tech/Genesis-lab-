
# ==========================================
# SYNAPSE OS
# EXPERIMENT 002
# MULTI-NEURON SYNAPTIC NETWORK
# ==========================================

import matplotlib.pyplot as plt

# Simulation settings
total_time = 150
dt = 1.0
tau = 20.0

threshold = 1.0
reset_voltage = 0.0

# Three neurons
neurons = {
    "A": 0.0,
    "B": 0.0,
    "C": 0.0
}

# Synaptic connection strengths
weights = {
    ("A", "B"): 0.8,
    ("B", "C"): 0.8
}

# Store spike times
spikes = {
    "A": [],
    "B": [],
    "C": []
}

# Store voltage history
voltage_history = {
    "A": [],
    "B": [],
    "C": []
}

# External input to neuron A
for t in range(total_time):

    current = {
        "A": 1.5 if 10 <= t < 80 else 0.0,
        "B": 0.0,
        "C": 0.0
    }

    # Send signals through synaptic connections
    if t > 0:
        if t - 1 in spikes["A"]:
            current["B"] += weights[("A", "B")]

        if t - 1 in spikes["B"]:
            current["C"] += weights[("B", "C")]

    # Update every neuron
    for name in neurons:

        voltage = neurons[name]

        voltage += (dt / tau) * (
            -voltage + current[name]
        )

        if voltage >= threshold:
            spikes[name].append(t)
            voltage = reset_voltage

        neurons[name] = voltage
        voltage_history[name].append(voltage)

# Display results
print("SYNAPSE NETWORK RESULTS")

for name in neurons:
    print(
        name,
        "Spike count:",
        len(spikes[name]),
        "Spike times:",
        spikes[name]
    )

# Plot neuron voltage
plt.figure(figsize=(13, 6))

for name in neurons:
    plt.plot(
        voltage_history[name],
        label=f"Neuron {name}"
    )

plt.axhline(
    threshold,
    linestyle="--",
    label="Threshold"
)

plt.xlabel("Time (ms)")
plt.ylabel("Membrane Voltage")
plt.title("SYNAPSE OS - Multi-Neuron Network")
plt.legend()
plt.grid()
plt.show()
