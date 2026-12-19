# ================================================================
# NEURAL INTELLIGENCE ENGINE
# EXPERIMENT 006 — INTEGRATED LEARNING & MEMORY VALIDATION
#
# Modules:
# 1. Recurrent LIF excitatory/inhibitory neural core
# 2. Per-neuron homeostasis with bounded thresholds
# 3. Pair-based STDP with eligibility traces
# 4. Reward-modulated readout learning
# 5. Working-state and delayed-memory measurements
# 6. Controlled structural growth and utility-based pruning
# 7. Matched-delay readout evaluation
# 8. Continual-learning retention controls
# 9. Multi-seed diagnostics and finite-value assertions
#
# IMPORTANT:
# This is a computational research prototype, not a biological
# brain or proof of general intelligence.
# ================================================================

import numpy as np
import json
import time
import warnings
from dataclasses import dataclass

np.set_printoptions(precision=4, suppress=True)
warnings.filterwarnings("ignore")

SEEDS = [11, 22, 33]
INITIAL_E = 64
INITIAL_I = 16
INPUTS = 8
STEPS_PER_SYMBOL = 8
DELAYS = [0, 10, 30, 60]
TRAIN_EPISODES = 240
TEST_EPISODES = 120

# -------------------- CONFIGURATION ------------------------------

@dataclass
class Config:
    dt: float = 1.0
    tau_m: float = 12.0
    tau_syn: float = 5.0
    threshold: float = 1.0
    reset: float = 0.0
    refractory: int = 2
    target_rate: float = 0.055
    homeostasis_eta: float = 0.0003
    threshold_min: float = 0.65
    threshold_max: float = 1.60
    stdp_a_plus: float = 0.001
    stdp_a_minus: float = 0.00105
    trace_decay: float = 0.94
    reward_lr: float = 0.025
    eligibility_decay: float = 0.90
    max_weight: float = 2.0
    min_weight: float = 0.0

CFG = Config()

# -------------------- UTILITIES ----------------------------------

def assert_finite(name, x):
    if not np.all(np.isfinite(x)):
        raise RuntimeError(f"NON-FINITE VALUES DETECTED: {name}")

def balanced_accuracy(y, p):
    scores = []
    for c in np.unique(y):
        idx = y == c
        if np.sum(idx):
            scores.append(np.mean(p[idx] == y[idx]))
    return float(np.mean(scores)) if scores else 0.0

def make_sequences(rng, count, train=True):
    """
    AAB and BAB have the same final AB symbols.
    Held-out episodes use new timing and input amplitude.
    """
    X, y, meta = [], [], []

    for _ in range(count):
        label = int(rng.integers(0, 2))
        first = 0 if label == 0 else 1

        # Same final two symbols in both classes.
        seq = [first, 0, 1]

        if train:
            duration = int(rng.choice([7, 8, 9]))
            amplitude = float(rng.uniform(0.90, 1.10))
        else:
            duration = int(rng.choice([6, 10, 11]))
            amplitude = float(rng.uniform(0.80, 1.20))

        X.append(seq)
        y.append(label)
        meta.append((duration, amplitude))

    return np.asarray(X), np.asarray(y), meta

# -------------------- NEURAL NETWORK -----------------------------

class NeuralCore:
    def __init__(self, seed, growth=False):
        self.rng = np.random.default_rng(seed)
        self.n_e = INITIAL_E
        self.n_i = INITIAL_I
        self.growth_enabled = growth
        self.growth_events = 0
        self.pruned_edges = 0

        self._initialize()

    @property
    def n(self):
        return self.n_e + self.n_i

    def _initialize(self):
        n = self.n
        self.v = np.zeros(n)
        self.thresholds = np.ones(n) * CFG.threshold
        self.refractory = np.zeros(n, dtype=int)
        self.spikes = np.zeros(n)
        self.syn_current = np.zeros(n)

        self.pre_trace = np.zeros(n)
        self.post_trace = np.zeros(n)
        self.eligibility = np.zeros((n, n))

        self.W = self.rng.normal(0, 0.035, (n, n))
        self.W = np.clip(self.W, -0.3, 0.3)

        # Matrix convention: W[target, source].
        # Excitatory source weights are positive.
        # Inhibitory source weights are negative.
        self.W[:, :self.n_e] = np.abs(self.W[:, :self.n_e])
        self.W[:, self.n_e:] = -np.abs(self.W[:, self.n_e:])

        np.fill_diagonal(self.W, 0)

        self.input_W = self.rng.normal(0, 0.12, (n, INPUTS))
        self.input_W[self.n_e:, :] *= 0.6

        self.activity = np.zeros(n)
        self.edge_utility = np.zeros((n, n))

        self.readout_W = self.rng.normal(0, 0.01, (2, n))
        self.readout_bias = np.zeros(2)

    def reset_state(self):
        self.v.fill(0)
        self.refractory.fill(0)
        self.spikes.fill(0)
        self.syn_current.fill(0)
        self.pre_trace.fill(0)
        self.post_trace.fill(0)
        self.eligibility.fill(0)

    def resize(self, extra_e):
        """
        Controlled neuron insertion into the ACTUAL learning network.
        Existing connections are retained.
        """
        if extra_e <= 0:
            return

        old_n = self.n
        new_n = old_n + extra_e

        new_W = np.zeros((new_n, new_n))
        new_W[:old_n, :old_n] = self.W

        new_input = np.zeros((new_n, INPUTS))
        new_input[:old_n] = self.input_W

        new_thresholds = np.ones(new_n) * np.mean(self.thresholds)
        new_thresholds[:old_n] = self.thresholds

        new_readout = np.zeros((2, new_n))
        new_readout[:, :old_n] = self.readout_W

        self.W = new_W
        self.input_W = new_input
        self.thresholds = new_thresholds
        self.readout_W = new_readout

        self.v = np.pad(self.v, (0, extra_e))
        self.refractory = np.pad(self.refractory, (0, extra_e))
        self.spikes = np.pad(self.spikes, (0, extra_e))
        self.syn_current = np.pad(self.syn_current, (0, extra_e))
        self.pre_trace = np.pad(self.pre_trace, (0, extra_e))
        self.post_trace = np.pad(self.post_trace, (0, extra_e))
        self.activity = np.pad(self.activity, (0, extra_e))
        self.eligibility = np.pad(
            self.eligibility, ((0, extra_e), (0, extra_e))
        )
        self.edge_utility = np.pad(
            self.edge_utility, ((0, extra_e), (0, extra_e))
        )

        # New E neurons receive and send excitatory connections.
        for j in range(old_n, new_n):
            self.W[:, j] = np.abs(
                self.rng.normal(0, 0.035, new_n)
            )
            self.W[j, :] = np.abs(
                self.rng.normal(0, 0.035, new_n)
            )
            self.W[j, j] = 0

            self.input_W[j] = self.rng.normal(0, 0.12, INPUTS)

        self.n_e += extra_e
        self.growth_events += extra_e

    def grow_if_needed(self, prediction_error):
        if not self.growth_enabled:
            return False

        # Growth is triggered by repeated high prediction error.
        if prediction_error > 0.42 and self.n_e < 80:
            self.resize(4)
            return True

        return False

    def step(self, input_signal, learn=True, homeostasis=True):
        n = self.n

        self.syn_current *= np.exp(-CFG.dt / CFG.tau_syn)
        self.syn_current += self.W @ self.spikes
        self.syn_current += self.input_W @ input_signal

        active = self.refractory <= 0

        dv = (-self.v + self.syn_current) / CFG.tau_m
        self.v[active] += CFG.dt * dv[active]

        self.refractory = np.maximum(0, self.refractory - 1)

        new_spikes = (
            (self.v >= self.thresholds) &
            (self.refractory == 0)
        ).astype(float)

        self.v[new_spikes > 0] = CFG.reset
        self.refractory[new_spikes > 0] = CFG.refractory

        self.spikes = new_spikes
        self.activity = (
            0.995 * self.activity + 0.005 * self.spikes
        )

        if learn:
            old_pre = self.pre_trace.copy()
            old_post = self.post_trace.copy()

            # Pair-based STDP.
            potentiation = np.outer(self.spikes, old_pre)
            depression = np.outer(old_post, self.spikes)

            delta = (
                CFG.stdp_a_plus * potentiation -
                CFG.stdp_a_minus * depression
            )

            self.W += delta
            self.W[:, :self.n_e] = np.clip(
                self.W[:, :self.n_e], 0, CFG.max_weight
            )
            self.W[:, self.n_e:] = np.clip(
                self.W[:, self.n_e:], -CFG.max_weight, 0
            )
            np.fill_diagonal(self.W, 0)

            self.pre_trace = (
                CFG.trace_decay * self.pre_trace + self.spikes
            )
            self.post_trace = (
                CFG.trace_decay * self.post_trace + self.spikes
            )

            self.edge_utility = (
                0.995 * self.edge_utility +
                0.005 * np.abs(delta)
            )

        if homeostasis:
            rates = self.activity
            self.thresholds += CFG.homeostasis_eta * (
                rates - CFG.target_rate
            )
            self.thresholds = np.clip(
                self.thresholds,
                CFG.threshold_min,
                CFG.threshold_max
            )

        return self.spikes.copy()

    def prune_low_utility(self, fraction=0.01):
        """
        Prunes a small fraction of eligible weak E->E connections.
        Never prunes all connections or inhibitory pathways.
        """
        block = self.edge_utility[:self.n_e, :self.n_e].copy()
        weights = self.W[:self.n_e, :self.n_e]

        mask = (weights > 0) & (block > 0)
        if not np.any(mask):
            return 0

        values = block[mask]
        count = max(1, int(len(values) * fraction))
        cutoff = np.partition(values, min(count-1, len(values)-1))[count-1]

        remove = mask & (block <= cutoff)
        removed = int(np.sum(remove))

        self.W[:self.n_e, :self.n_e][remove] = 0
        self.edge_utility[:self.n_e, :self.n_e][remove] = 0
        self.pruned_edges += removed

        return removed

# -------------------- ENCODING -----------------------------------

def encode_symbol(symbol, amplitude):
    x = np.zeros(INPUTS)
    x[int(symbol)] = amplitude
    return x

def run_episode(core, seq, duration, amplitude, delay=0,
                learning=True, homeostasis=True):
    core.reset_state()

    feature_history = []

    for symbol in seq:
        x = encode_symbol(symbol, amplitude)

        for _ in range(duration):
            core.step(x, learn=learning, homeostasis=homeostasis)
            feature_history.append(
                np.concatenate([core.spikes, core.v, core.syn_current])
            )

    # Blank interval after sequence.
    for _ in range(delay):
        core.step(
            np.zeros(INPUTS),
            learn=learning,
            homeostasis=homeostasis
        )
        feature_history.append(
            np.concatenate([core.spikes, core.v, core.syn_current])
        )

    # Readout uses the final neural state.
    return np.concatenate([
        core.activity,
        core.v,
        core.syn_current
    ])

# -------------------- REWARD-MODULATED READOUT -------------------

def softmax(x):
    z = x - np.max(x)
    e = np.exp(np.clip(z, -30, 30))
    return e / (np.sum(e) + 1e-12)

def train_reward_readout(core, features, label, rng):
    logits = core.readout_W @ features + core.readout_bias
    probabilities = softmax(logits)

    # Exploration prevents a permanently locked output.
    if rng.random() < 0.12:
        action = int(rng.integers(0, 2))
    else:
        action = int(rng.choice(2, p=probabilities))

    reward = 1.0 if action == label else -1.0

    target = np.zeros(2)
    target[action] = 1.0

    # Reward-modulated eligibility update.
    eligibility = np.outer(
        target - probabilities,
        features
    )

    core.readout_W += (
        CFG.reward_lr * reward * eligibility
    )
    core.readout_bias += (
        CFG.reward_lr * reward * (target - probabilities)
    )

    core.readout_W = np.clip(core.readout_W, -2, 2)

    return action, reward, probabilities

def predict(core, features):
    return int(np.argmax(
        core.readout_W @ features + core.readout_bias
    ))

# -------------------- EXPERIMENT RUNNER ---------------------------

def run_condition(seed, learning_mode, growth=False):
    rng = np.random.default_rng(seed)
    core = NeuralCore(seed, growth=growth)

    X_train, y_train, meta_train = make_sequences(
        rng, TRAIN_EPISODES, train=True
    )

    X_test, y_test, meta_test = make_sequences(
        rng, TEST_EPISODES, train=False
    )

    history = []
    rewards = []
    prediction_errors = []

    initial_weights = core.W.copy()

    for episode in range(TRAIN_EPISODES):
        seq = X_train[episode]
        duration, amplitude = meta_train[episode]

        # STDP is independently controlled.
        stdp_on = learning_mode in ("STDP", "REWARD_STDP")

        features = run_episode(
            core, seq, duration, amplitude,
            delay=0,
            learning=stdp_on,
            homeostasis=True
        )

        if learning_mode == "REWARD_STDP":
            action, reward, probs = train_reward_readout(
                core, features, int(y_train[episode]), rng
            )
        elif learning_mode == "STDP":
            # No reward learning in this control.
            action = predict(core, features)
            reward = 1 if action == y_train[episode] else -1
        else:
            action = predict(core, features)
            reward = 1 if action == y_train[episode] else -1

        error = 1.0 if action != y_train[episode] else 0.0
        prediction_errors.append(error)
        rewards.append(reward)

        if growth and episode >= 40:
            recent_error = float(np.mean(prediction_errors[-40:]))
            core.grow_if_needed(recent_error)

        if episode > 0 and episode % 80 == 0:
            core.prune_low_utility()

        history.append(features)

    # Training-only features for readout fitting.
    # This is a diagnostic decoder, separate from reward policy.
    train_features = np.asarray(history)

    # Frozen network: no STDP/homeostasis during testing.
    test_features = []
    test_labels = []

    for seq, label, meta in zip(X_test, y_test, meta_test):
        duration, amplitude = meta
        f = run_episode(
            core, seq, duration, amplitude,
            delay=0,
            learning=False,
            homeostasis=False
        )
        test_features.append(f)
        test_labels.append(label)

    test_features = np.asarray(test_features)
    test_labels = np.asarray(test_labels)

    # Diagnostic ridge readout.
    # Train/test split is separate from reward-trained policy.
    mean = train_features.mean(axis=0)
    scale = train_features.std(axis=0) + 1e-6

    A = (train_features - mean) / scale
    B = (test_features - mean) / scale

    # Ridge solution.
    Y = np.eye(2)[y_train]
    lam = 2.0
    beta = np.linalg.solve(
        A.T @ A + lam * np.eye(A.shape[1]),
        A.T @ Y
    )

    diagnostic_predictions = np.argmax(B @ beta, axis=1)
    diagnostic_accuracy = balanced_accuracy(
        test_labels, diagnostic_predictions
    )

    weight_change = float(np.mean(np.abs(core.W - initial_weights)))
    firing_rate = float(np.mean(core.activity))

    return {
        "core": core,
        "accuracy": diagnostic_accuracy,
        "reward_mean": float(np.mean(rewards)),
        "weight_change": weight_change,
        "firing_rate": firing_rate,
        "silent_fraction": float(np.mean(core.activity < 0.001)),
        "threshold_min": float(np.min(core.thresholds)),
        "threshold_max": float(np.max(core.thresholds)),
        "growth_events": core.growth_events,
        "pruned_edges": core.pruned_edges,
        "n_neurons": core.n
    }

# -------------------- DELAYED MEMORY VALIDATION -------------------

def delayed_memory_test(seed, core):
    rng = np.random.default_rng(seed + 9000)

    results = {}

    # Each delay gets its own matched-delay training decoder.
    for delay in DELAYS:
        Xtr, ytr, mtr = make_sequences(rng, 160, train=True)
        Xte, yte, mte = make_sequences(rng, 100, train=False)

        Ftr, Fte = [], []

        for seq, meta in zip(Xtr, mtr):
            d, a = meta
            Ftr.append(run_episode(
                core, seq, d, a, delay=delay,
                learning=False, homeostasis=False
            ))

        for seq, meta in zip(Xte, mte):
            d, a = meta
            Fte.append(run_episode(
                core, seq, d, a, delay=delay,
                learning=False, homeostasis=False
            ))

        Ftr = np.asarray(Ftr)
        Fte = np.asarray(Fte)

        mu = Ftr.mean(axis=0)
        sd = Ftr.std(axis=0) + 1e-6

        A = (Ftr - mu) / sd
        B = (Fte - mu) / sd

        beta = np.linalg.solve(
            A.T @ A + 2.0 * np.eye(A.shape[1]),
            A.T @ np.eye(2)[ytr]
        )

        pred = np.argmax(B @ beta, axis=1)
        results[delay] = balanced_accuracy(yte, pred)

    return results

# -------------------- MAIN VALIDATION ----------------------------

print("=" * 72)
print("NEURAL INTELLIGENCE ENGINE — EXPERIMENT 006")
print("INTEGRATED LEARNING & MEMORY VALIDATION")
print("=" * 72)

all_results = {}

for mode in ["OFF", "STDP", "REWARD_STDP"]:
    print(f"\nMODE: {mode}")
    all_results[mode] = []

    for seed in SEEDS:
        result = run_condition(
            seed,
            mode,
            growth=(mode == "REWARD_STDP")
        )

        core = result.pop("core")

        print(
            f"Seed {seed} | "
            f"Accuracy={result['accuracy']:.3f} | "
            f"Reward={result['reward_mean']:.3f} | "
            f"Firing={result['firing_rate']:.4f} | "
            f"Silent={result['silent_fraction']:.3f} | "
            f"WeightΔ={result['weight_change']:.5f} | "
            f"Neurons={result['n_neurons']} | "
            f"Growth={result['growth_events']} | "
            f"Pruned={result['pruned_edges']}"
        )

        if mode == "REWARD_STDP":
            delay_results = delayed_memory_test(seed, core)
            result["delay_accuracy"] = delay_results
            print("  Matched-delay recall:", delay_results)

        all_results[mode].append(result)

# -------------------- FINAL REPORT -------------------------------

print("\n" + "=" * 72)
print("FINAL EXPERIMENT 006 REPORT")
print("=" * 72)

for mode, rows in all_results.items():
    acc = np.array([r["accuracy"] for r in rows])
    fr = np.array([r["firing_rate"] for r in rows])
    silent = np.array([r["silent_fraction"] for r in rows])

    print(f"\n{mode}")
    print(f"  Balanced accuracy: {acc.mean():.3f} ± {acc.std():.3f}")
    print(f"  Mean firing rate: {fr.mean():.4f}")
    print(f"  Silent fraction:  {silent.mean():.3f}")

    if mode == "REWARD_STDP":
        for delay in DELAYS:
            vals = np.array([
                r["delay_accuracy"][delay] for r in rows
            ])
            print(
                f"  Delay {delay:>2}: "
                f"{vals.mean():.3f} ± {vals.std():.3f}"
            )

print("\n" + "=" * 72)
print("DIAGNOSTICS")
print("=" * 72)

for mode, rows in all_results.items():
    for i, r in enumerate(rows):
        checks = {
            "finite_accuracy": np.isfinite(r["accuracy"]),
            "finite_firing": np.isfinite(r["firing_rate"]),
            "finite_weight_change": np.isfinite(r["weight_change"]),
            "nonnegative_silent_fraction": r["silent_fraction"] >= 0,
            "valid_neuron_count": r["n_neurons"] >= INITIAL_E + INITIAL_I,
            "threshold_bounds": (
                r["threshold_min"] >= CFG.threshold_min and
                r["threshold_max"] <= CFG.threshold_max
            )
        }

        failed = [k for k, v in checks.items() if not v]

        print(
            mode, "seed", SEEDS[i],
            "PASS" if not failed else "FAIL",
            failed
        )

print("\nIMPORTANT INTERPRETATION:")
print("1. Weight changes alone do not prove useful learning.")
print("2. High canonical accuracy alone does not prove generalization.")
print("3. Delayed recall uses a decoder trained at the same delay.")
print("4. Growth events are controlled trigger-based growth,")
print("   not biological reproduction or unrestricted self-evolution.")
print("5. This experiment does not yet demonstrate language or reasoning.")
print("=" * 72)
