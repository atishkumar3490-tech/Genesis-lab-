import warnings

import pytest
import torch
from torch import nn

from genesis.memory import (
    Consolidator,
    EpisodicMemory,
    GatedWorkingMemory,
    MemorySubsystem,
    ReplayBuffer,
)


def test_working_memory_updates_and_rejects_non_finite_features():
    memory = GatedWorkingMemory(3, 2)
    state = memory.init_state(1)
    updated, gate = memory.step(torch.tensor([[1.0, -1.0, 0.5]]), state)
    assert updated.shape == (1, 2)
    assert gate.shape == (1, 2)
    assert torch.isfinite(updated).all()
    with pytest.raises(ValueError, match="NaN or Inf"):
        memory.step(torch.tensor([[float("nan"), 0.0, 1.0]]), state)


def test_episodic_memory_writes_detached_values_and_recalls():
    memory = EpisodicMemory(key_dim=3, value_dim=2, capacity=2)
    store = memory.init_store(1)
    key = torch.tensor([[1.0, 0.0, 0.0]], requires_grad=True)
    value = torch.tensor([[0.25, 0.75]], requires_grad=True)
    store = memory.write(store, key, value, meta=torch.tensor([9]))
    recalled = memory.read(store, key)
    assert recalled.valid.tolist() == [True]
    assert recalled.index.tolist() == [0]
    assert torch.allclose(recalled.retrieved, value.detach())
    assert not store.keys.requires_grad
    assert not store.values.requires_grad
    assert store.meta[0, 0].item() == 9


def test_episodic_memory_uses_fifo_capacity():
    memory = EpisodicMemory(2, 2, capacity=2)
    store = memory.init_store(1)
    for vector in (torch.tensor([[1.0, 0.0]]), torch.tensor([[0.0, 1.0]]),
                   torch.tensor([[-1.0, 0.0]])):
        store = memory.write(store, vector, vector)
    assert store.valid.sum().item() == 2
    assert store.ptr.item() == 3
    assert sorted(store.age[0][store.valid[0]].tolist()) == [1, 2]


def test_replay_buffer_samples_deterministically_and_respects_capacity():
    inputs = torch.arange(20, dtype=torch.float32).reshape(10, 2)
    targets = torch.arange(10)
    first = ReplayBuffer(capacity=4, seed=17)
    second = ReplayBuffer(capacity=4, seed=17)
    first.record(inputs, targets)
    second.record(inputs, targets)
    first_sample = first.sample(6)
    second_sample = second.sample(6)
    assert len(first) == 4
    assert first.seen == 10
    assert torch.equal(first_sample[0], second_sample[0])
    assert torch.equal(first_sample[1], second_sample[1])
    with pytest.raises(ValueError, match="empty"):
        ReplayBuffer(1).sample(1)


def test_consolidation_interface_fixes_historical_system_nameerror():
    system = nn.Linear(2, 2)
    replay = ReplayBuffer(capacity=8, seed=2)
    replay.record(torch.tensor([[1.0, 0.0], [0.0, 1.0]]), torch.tensor([0, 1]))
    consolidator = Consolidator(system, replay, lr=0.05)
    before = system.weight.detach().clone()
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        info = consolidator.step(
            (torch.tensor([[1.0, 0.0]]), torch.tensor([0])),
            n_replay=2,
        )
    assert set(info) == {"new", "replay"}
    assert all(torch.isfinite(torch.tensor(value)) for value in info.values())
    assert not torch.equal(before, system.weight.detach())
    replay_only = consolidator.step(None, n_replay=2)
    assert set(replay_only) == {"replay"}
    with pytest.raises(ValueError, match="nothing to consolidate"):
        Consolidator(nn.Linear(2, 2), ReplayBuffer(2)).step(None)


def test_memory_reset_clears_working_state_and_optionally_keeps_episodes():
    memory = MemorySubsystem(feature_dim=3, working_units=2, episodic_capacity=4)
    state = memory.new_state(1)
    features = torch.tensor([[1.0, 0.0, 0.0]])
    state.working, _ = memory.working_memory.step(features, state.working)
    state.episodic = memory.episodic_memory.write(state.episodic, features, features)

    kept = memory.reset_state(state)
    assert torch.count_nonzero(kept.working).item() == 0
    assert kept.episodic is state.episodic
    cleared = memory.reset_state(state, keep_episodic=False)
    assert torch.count_nonzero(cleared.working).item() == 0
    assert not cleared.episodic.valid.any()
    assert cleared.episodic.ptr.item() == 0


def test_replay_buffer_clear_resets_state():
    replay = ReplayBuffer(2, seed=1)
    inputs = torch.arange(8, dtype=torch.float32).reshape(4, 2)
    targets = torch.arange(4)
    replay.record(inputs, targets)
    first_sample = replay.sample(4)
    replay.clear()
    assert len(replay) == 0
    assert replay.seen == 0
    replay.record(inputs, targets)
    replay_sample = replay.sample(4)
    assert torch.equal(first_sample[0], replay_sample[0])
    assert torch.equal(first_sample[1], replay_sample[1])
