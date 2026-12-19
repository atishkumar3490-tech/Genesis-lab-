
import math

print("=" * 60)
print("SYNAPSE OS - EXPERIMENT 011A")
print("CONNECTED SNN: SIGNAL PROPAGATION")
print("=" * 60)

# ------------------------------------------
# 1. NETWORK CONFIGURATION
# ------------------------------------------

TAU_M = 20.0
TAU_SYN = 5.0
THRESHOLD = 1.0
RESET = 0.0

DT = 1.0
TOTAL_TIME = 160
SYNAPTIC_WEIGHT = 6.0

NEURONS = ["A", "B", "C"]

DECAY_M = math.exp(-DT / TAU_M)
DECAY_SYN = math.exp(-DT / TAU_SYN)


# ------------------------------------------
# 2. CONNECTED SNN SIMULATOR
# ------------------------------------------

def run_network(connection_enabled):

    voltage = [RESET, RESET, RESET]
    synaptic_current = [0.0, 0.0, 0.0]

    spike_times = {
        "A": [],
        "B": [],
        "C": []
    }

    scheduled_events = [[], [], []]

    for step in range(TOTAL_TIME):

        current_time = step * DT

        # External input only to neuron A
        external_current = (
            1.5 if 10 <= current_time < 60 else 0.0
        )

        # Synaptic current naturally decays
        for i in range(3):
            synaptic_current[i] *= DECAY_SYN

        # Deliver scheduled synaptic events
        for i in range(3):

            remaining_events = []

            for delivery_step, weight in scheduled_events[i]:

                if delivery_step <= step:
                    synaptic_current[i] += weight
                else:
                    remaining_events.append(
                        (delivery_step, weight)
                    )

            scheduled_events[i] = remaining_events

        # Process all neurons
        for i in range(3):

            external = external_current if i == 0 else 0.0

            total_current = (
                external + synaptic_current[i]
            )

            voltage[i] = (
                total_current
                + (voltage[i] - total_current) * DECAY_M
            )

            # Spike generation
            if voltage[i] >= THRESHOLD:

                spike_times[NEURONS[i]].append(
                    current_time
                )

                voltage[i] = RESET

                # A -> B and B -> C
                if connection_enabled and i < 2:

                    scheduled_events[i + 1].append(
                        (step + 1, SYNAPTIC_WEIGHT)
                    )

    return spike_times


# ------------------------------------------
# 3. CONTROL: DISCONNECTED NETWORK
# ------------------------------------------

print("\nPHASE 1: DISCONNECTED CONTROL")

control = run_network(False)

for neuron in NEURONS:
    print(neuron, "Spikes:", control[neuron])


# ------------------------------------------
# 4. TEST: CONNECTED NETWORK
# ------------------------------------------

print("\nPHASE 2: CONNECTED NETWORK")

connected = run_network(True)

for neuron in NEURONS:
    print(neuron, "Spikes:", connected[neuron])


# ------------------------------------------
# 5. PROPAGATION ANALYSIS
# ------------------------------------------

print("\nPHASE 3: PROPAGATION ANALYSIS")

for source, target in [("A", "B"), ("B", "C")]:

    source_spikes = connected[source]
    target_spikes = connected[target]

    print("\nConnection:", source, "->", target)

    print("Source spikes:", len(source_spikes))
    print("Target spikes:", len(target_spikes))

    if source_spikes and target_spikes:

        print("First source spike:", source_spikes[0])
        print("First target spike:", target_spikes[0])

        delay = target_spikes[0] - source_spikes[0]

        print("First-spike delay:", delay)

    else:
        print("Propagation not observed")


# ------------------------------------------
# 6. VALIDATION
# ------------------------------------------

print("\nPHASE 4: VALIDATION")

control_valid = (
    len(control["A"]) > 0
    and len(control["B"]) == 0
    and len(control["C"]) == 0
)

connected_valid = (
    len(connected["A"]) > 0
    and len(connected["B"]) > 0
    and len(connected["C"]) > 0
)

causal_order_valid = (
    connected["A"][0]
    < connected["B"][0]
    < connected["C"][0]
)

print("Disconnected control:", control_valid)
print("Connected propagation:", connected_valid)
print("Temporal order:", causal_order_valid)

if control_valid and connected_valid and causal_order_valid:
    print("\nEXPERIMENT 011A: PASS")
else:
    print("\nEXPERIMENT 011A: INVESTIGATION REQUIRED")

print("\nIMPORTANT:")
print("No STDP implemented.")
print("No autonomous learning.")
print("No structural growth.")
print("Synaptic weight is fixed.")
print("=" * 60)
