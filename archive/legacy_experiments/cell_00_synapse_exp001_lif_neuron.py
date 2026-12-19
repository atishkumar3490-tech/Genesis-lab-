
# SYNAPSE OS
# Experiment 001: First Spiking Neuron
# Model: Leaky Integrate-and-Fire (LIF)

dt = 1.0
tau = 20.0
resistance = 1.0

threshold = 1.0
reset_voltage = 0.0

voltage = 0.0
spikes = []

for t in range(100):

    current = 1.5 if 10 <= t < 60 else 0.0

    voltage += (dt / tau) * (
        -voltage + resistance * current
    )

    if voltage >= threshold:
        spikes.append(t)
        voltage = reset_voltage

    print(
        f"Time: {t:03d} ms | "
        f"Voltage: {voltage:.3f} | "
        f"Input: {current:.1f}"
    )

print("\nNEURAL EXPERIMENT RESULT")
print("Spike count:", len(spikes))
print("Spike times:", spikes)
