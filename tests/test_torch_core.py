import pytest
import torch

from genesis import NIEConfig, NIECore, NumericalInstabilityError


def test_default_population_split_and_sparse_connectivity():
    core = NIECore()
    assert (core.n_exc, core.n_inh) == (102, 26)
    assert core.synapse_count == int(core.recurrent_mask.sum().item())
    assert core.synapse_count < core.n_neurons**2 - core.n_neurons


def test_dales_law_survives_parameter_updates():
    core = NIECore()
    with torch.no_grad():
        core.recurrent_raw.add_(torch.randn_like(core.recurrent_raw))
    weights = core.recurrent_weight()
    assert torch.all(weights[:, :core.n_exc] >= 0)
    assert torch.all(weights[:, core.n_exc:] <= 0)
    assert torch.count_nonzero(weights * (1 - core.recurrent_mask)) == 0
    assert torch.count_nonzero(torch.diagonal(weights)) == 0


def test_identical_seeds_are_bitwise_reproducible():
    inputs = torch.randn(2, 12, 8, generator=torch.Generator().manual_seed(43))
    first = NIECore(NIEConfig(seed=7))(inputs)
    second = NIECore(NIEConfig(seed=7))(inputs)
    assert torch.equal(first.spikes, second.spikes)
    assert torch.equal(first.readout, second.readout)
    assert torch.equal(first.state.voltage, second.state.voltage)


def test_reset_state_isolation():
    core = NIECore()
    inputs = torch.randn(1, 10, 8, generator=torch.Generator().manual_seed(2))
    core(inputs)
    after_reset = core(inputs, state=core.reset_state(1))
    fresh = core(inputs)
    assert torch.equal(after_reset.spikes, fresh.spikes)
    assert torch.equal(after_reset.readout, fresh.readout)


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), -float("inf")])
def test_nan_and_inf_inputs_are_detected(invalid):
    core = NIECore()
    inputs = torch.zeros(1, 2, 8)
    inputs[0, 0, 0] = invalid
    with pytest.raises(NumericalInstabilityError):
        core(inputs)
