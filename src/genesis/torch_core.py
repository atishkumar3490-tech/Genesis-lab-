"""Modular ALIF excitatory/inhibitory core ported from NIE Neural Core v1."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Optional

import torch
from torch import nn
from torch.nn import functional as F


class NIEConfigError(ValueError):
    """Raised when a core configuration is invalid."""


class NumericalInstabilityError(RuntimeError):
    """Raised when inputs or neural dynamics contain non-finite values."""


@dataclass
class NIEConfig:
    n_neurons: int = 128
    ei_ratio: float = 0.8
    input_dim: int = 8
    output_dim: int = 4
    dt: float = 1.0
    v_threshold: float = 1.0
    beta_adapt: float = 1.0
    tau_mem_e: tuple[float, float] = (10.0, 60.0)
    tau_mem_i: tuple[float, float] = (5.0, 20.0)
    tau_adapt_e: tuple[float, float] = (50.0, 400.0)
    tau_adapt_i: tuple[float, float] = (20.0, 150.0)
    slow_fraction: float = 0.35
    tau_mem_slow: tuple[float, float] = (15.0, 24.0)
    tau_adapt_slow: tuple[float, float] = (800.0, 2400.0)
    beta_adapt_slow: float = 1.0
    eprop_decay: float = 0.9
    readout_fast_decay: float = 0.45
    readout_slow_decay: float = 0.94
    refractory_steps: int = 0
    surrogate_gamma: float = 5.0
    detach_reset: bool = True
    v_clamp: float = 20.0
    connection_prob: float = 0.2
    recurrent_scale: float = 0.9
    input_gain: float = 6.0
    readout_tau: float = 10.0
    homeostasis_enabled: bool = True
    target_rate_e: float = 0.02
    target_rate_i: float = 0.05
    homeostasis_lr: float = 5.0
    homeostasis_momentum: float = 0.1
    homeostasis_max_step: float = 0.02
    threshold_offset_min: float = -0.8
    threshold_offset_max: float = 3.0
    explode_limit: float = 1000.0
    seed: Optional[int] = 0
    dtype: str = "float32"

    def __post_init__(self) -> None:
        self.validate()

    @property
    def n_exc(self) -> int:
        return int(round(self.n_neurons * self.ei_ratio))

    @property
    def n_inh(self) -> int:
        return self.n_neurons - self.n_exc

    def validate(self) -> None:
        if not isinstance(self.n_neurons, int) or self.n_neurons < 2:
            raise NIEConfigError("n_neurons must be an int >= 2")
        if not 0.0 < self.ei_ratio < 1.0 or not self.n_exc or not self.n_inh:
            raise NIEConfigError("ei_ratio must produce non-empty E and I populations")
        if self.input_dim < 1 or self.output_dim < 1:
            raise NIEConfigError("input_dim and output_dim must be >= 1")
        if self.dt <= 0 or self.v_threshold <= 0 or self.beta_adapt < 0:
            raise NIEConfigError("dt and v_threshold must be positive; beta_adapt cannot be negative")
        for name in ("tau_mem_e", "tau_mem_i", "tau_adapt_e", "tau_adapt_i"):
            lo, hi = getattr(self, name)
            if lo <= 0 or hi <= lo:
                raise NIEConfigError(f"{name} must satisfy 0 < min < max")
        lo, hi = self.tau_mem_slow
        if lo <= 0 or hi <= lo:
            raise NIEConfigError("tau_mem_slow must satisfy 0 < min < max")
        lo, hi = self.tau_adapt_slow
        if lo <= 0 or hi <= lo:
            raise NIEConfigError("tau_adapt_slow must satisfy 0 < min < max")
        if not 0.0 <= self.slow_fraction < 1.0 or self.beta_adapt_slow < 0:
            raise NIEConfigError("invalid slow-timescale ALIF settings")
        if not 0.0 <= self.eprop_decay < 1.0:
            raise NIEConfigError("eprop_decay must be in [0, 1)")
        if not 0.0 <= self.readout_fast_decay < 1.0:
            raise NIEConfigError("readout_fast_decay must be in [0, 1)")
        if not 0.0 <= self.readout_slow_decay < 1.0:
            raise NIEConfigError("readout_slow_decay must be in [0, 1)")
        if self.refractory_steps < 0 or self.surrogate_gamma <= 0:
            raise NIEConfigError("refractory_steps must be non-negative and surrogate_gamma positive")
        if self.v_clamp <= self.v_threshold or self.explode_limit <= self.v_clamp:
            raise NIEConfigError("explode_limit must exceed v_clamp, which must exceed v_threshold")
        if not 0.0 < self.connection_prob <= 1.0 or self.recurrent_scale < 0:
            raise NIEConfigError("invalid recurrent connectivity settings")
        if self.input_gain <= 0 or self.readout_tau <= 0:
            raise NIEConfigError("input_gain and readout_tau must be positive")
        if not 0.0 <= self.target_rate_e < 1.0 or not 0.0 <= self.target_rate_i < 1.0:
            raise NIEConfigError("target rates must be in [0, 1)")
        if self.homeostasis_lr < 0 or not 0 < self.homeostasis_momentum <= 1:
            raise NIEConfigError("invalid homeostasis learning settings")
        if self.homeostasis_max_step <= 0 or self.threshold_offset_min >= self.threshold_offset_max:
            raise NIEConfigError("invalid homeostasis bounds")
        if self.v_threshold + self.threshold_offset_min <= 0:
            raise NIEConfigError("minimum effective threshold must be positive")
        if self.dtype not in ("float32", "float64"):
            raise NIEConfigError("dtype must be 'float32' or 'float64'")


class _SurrogateSpike(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value: torch.Tensor, gamma: float) -> torch.Tensor:
        ctx.save_for_backward(value)
        ctx.gamma = gamma
        return (value > 0).to(value.dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (value,) = ctx.saved_tensors
        derivative = 1.0 / (1.0 + ctx.gamma * value.abs()) ** 2
        return grad_output * derivative, None


def _tau_from_raw(raw: torch.Tensor, bounds: tuple[float, float]) -> torch.Tensor:
    return bounds[0] + (bounds[1] - bounds[0]) * torch.sigmoid(raw)


def _raw_from_tau(tau: torch.Tensor, bounds: tuple[float, float]) -> torch.Tensor:
    fraction = ((tau - bounds[0]) / (bounds[1] - bounds[0])).clamp(1e-3, 1.0 - 1e-3)
    return torch.logit(fraction)


class _ALIFPopulation(nn.Module):
    def __init__(
        self,
        size: int,
        config: NIEConfig,
        tau_mem: tuple[float, float],
        tau_adapt: tuple[float, float],
        generator: torch.Generator,
    ):
        super().__init__()
        self.dt = config.dt
        self.threshold = config.v_threshold
        self.beta = config.beta_adapt
        self.gamma = config.surrogate_gamma
        self.v_clamp = config.v_clamp
        self.refractory_steps = config.refractory_steps
        self.detach_reset = config.detach_reset
        self.tau_mem_bounds = tau_mem
        self.tau_adapt_bounds = tau_adapt
        mem = self._log_uniform(size, tau_mem, generator)
        adapt = self._log_uniform(size, tau_adapt, generator)
        self.tau_mem_raw = nn.Parameter(_raw_from_tau(mem, tau_mem))
        self.tau_adapt_raw = nn.Parameter(_raw_from_tau(adapt, tau_adapt))

    @staticmethod
    def _log_uniform(size: int, bounds: tuple[float, float], generator: torch.Generator):
        lo, hi = bounds
        sample = torch.rand(size, generator=generator)
        return torch.exp(math.log(lo) + sample * (math.log(hi) - math.log(lo)))

    def decay_factors(self) -> tuple[torch.Tensor, torch.Tensor]:
        alpha = torch.exp(-self.dt / _tau_from_raw(self.tau_mem_raw, self.tau_mem_bounds))
        rho = torch.exp(-self.dt / _tau_from_raw(self.tau_adapt_raw, self.tau_adapt_bounds))
        return alpha, rho

    def step(
        self,
        current: torch.Tensor,
        voltage: torch.Tensor,
        adaptation: torch.Tensor,
        refractory: torch.Tensor,
        previous_spike: torch.Tensor,
        alpha: torch.Tensor,
        rho: torch.Tensor,
        threshold_offset: torch.Tensor,
        slow_mask: torch.Tensor,
        beta_adapt_slow: float,
    ):
        adaptation = rho * adaptation + (1.0 - rho) * previous_spike
        threshold = (
            self.threshold + threshold_offset + self.beta * adaptation
            + beta_adapt_slow * slow_mask * adaptation
        )
        voltage_raw = alpha * voltage + (1.0 - alpha) * current
        voltage_pre = voltage_raw.clamp(-self.v_clamp, self.v_clamp)
        spike = _SurrogateSpike.apply(voltage_pre - threshold, self.gamma)
        if self.refractory_steps:
            spike = spike * (refractory <= 0).to(spike.dtype)
            refractory = torch.where(
                spike.detach() > 0.5,
                torch.full_like(refractory, float(self.refractory_steps)),
                (refractory - 1.0).clamp(min=0.0),
            )
        reset_spike = spike.detach() if self.detach_reset else spike
        voltage = voltage_pre - reset_spike * threshold
        return spike, voltage, adaptation, refractory, voltage_raw


@dataclass
class ModelState:
    voltage: torch.Tensor
    adaptation: torch.Tensor
    refractory: torch.Tensor
    spikes: torch.Tensor

    def detach(self) -> "ModelState":
        return ModelState(
            self.voltage.detach(),
            self.adaptation.detach(),
            self.refractory.detach(),
            self.spikes.detach(),
        )


@dataclass
class CoreOutput:
    spikes: torch.Tensor
    readout: torch.Tensor
    state: ModelState
    rates: torch.Tensor
    stats: dict[str, float]
    eligibility_input: Optional[torch.Tensor] = None
    eligibility_recurrent: Optional[torch.Tensor] = None
    readout_eligibility: Optional[torch.Tensor] = None
    working_readout_eligibility: Optional[torch.Tensor] = None
    working_trace: Optional[torch.Tensor] = None
    fast_trace: Optional[torch.Tensor] = None


class NIECore(nn.Module):
    """Sparse recurrent ALIF core with Dale-constrained E/I connectivity."""

    def __init__(self, config: Optional[NIEConfig] = None):
        super().__init__()
        self.cfg = config or NIEConfig()
        self.cfg.validate()
        self.n_exc = self.cfg.n_exc
        self.n_inh = self.cfg.n_inh
        self.n_neurons = self.cfg.n_neurons
        generator = torch.Generator(device="cpu")
        if self.cfg.seed is None:
            generator.seed()
        else:
            generator.manual_seed(self.cfg.seed)

        self.input_weight = nn.Parameter(torch.randn(
            self.n_neurons, self.cfg.input_dim, generator=generator
        ) * (self.cfg.input_gain / math.sqrt(self.cfg.input_dim)))
        self.input_bias = nn.Parameter(torch.zeros(self.n_neurons))

        sign = torch.cat((torch.ones(self.n_exc), -torch.ones(self.n_inh)))
        mask = (torch.rand(self.n_neurons, self.n_neurons, generator=generator)
                < self.cfg.connection_prob).to(torch.float32)
        mask.fill_diagonal_(0.0)
        if mask.sum().item() == 0:
            raise NIEConfigError("recurrent mask is empty; increase connection_prob")
        magnitudes = torch.rand(self.n_neurons, self.n_neurons, generator=generator)
        magnitudes *= mask
        magnitudes *= torch.cat((
            torch.ones(self.n_exc),
            torch.full((self.n_inh,), self.n_exc / self.n_inh),
        )).unsqueeze(0)
        initial_weights = sign.unsqueeze(0) * magnitudes
        radius = torch.linalg.eigvals(initial_weights.double()).abs().max().detach().item()
        if radius <= 0:
            raise NIEConfigError("recurrent matrix has zero spectral radius")
        magnitudes *= self.cfg.recurrent_scale / radius
        self.weight_cap = max(magnitudes.max().item() * 5.0, 1e-6)
        safe_magnitudes = magnitudes.clamp(min=1e-6, max=20.0)
        self.recurrent_raw = nn.Parameter(torch.log(torch.expm1(safe_magnitudes)))
        self.register_buffer("recurrent_sign", sign)
        self.register_buffer("recurrent_mask", mask)

        self.pop_e = _ALIFPopulation(
            self.n_exc, self.cfg, self.cfg.tau_mem_e, self.cfg.tau_adapt_e, generator
        )
        self.pop_i = _ALIFPopulation(
            self.n_inh, self.cfg, self.cfg.tau_mem_i, self.cfg.tau_adapt_i, generator
        )
        self.readout_kappa = math.exp(-self.cfg.dt / self.cfg.readout_tau)
        self.readout = nn.Linear(self.n_exc, self.cfg.output_dim)
        with torch.no_grad():
            self.readout.weight.copy_(
                torch.randn(self.cfg.output_dim, self.n_exc, generator=generator)
                / math.sqrt(self.n_exc)
            )
            self.readout.bias.zero_()
        target_rate = torch.cat((
            torch.full((self.n_exc,), self.cfg.target_rate_e),
            torch.full((self.n_inh,), self.cfg.target_rate_i),
        ))
        self.register_buffer("target_rate", target_rate)
        self.register_buffer("rate_ema", target_rate.clone())
        self.register_buffer("threshold_offset", torch.zeros(self.n_neurons))
        slow_mask = torch.zeros(self.n_neurons, dtype=torch.bool)
        slow_count = min(
            self.n_exc - 1,
            int(round(self.n_exc * self.cfg.slow_fraction)),
        )
        slow_mask[:slow_count] = True
        self.register_buffer("slow_mask", slow_mask)
        self.n_slow = slow_count
        self.working_readout = (
            nn.Parameter(torch.zeros(self.cfg.output_dim, self.n_exc))
            if slow_count
            else None
        )
        self.to(dtype=getattr(torch, self.cfg.dtype))

    def recurrent_weight(self) -> torch.Tensor:
        """Return W[target, source], with source signs and absent edges enforced."""
        magnitudes = F.softplus(self.recurrent_raw).clamp(max=self.weight_cap)
        return magnitudes * self.recurrent_mask * self.recurrent_sign.unsqueeze(0)

    @property
    def synapse_count(self) -> int:
        return int(self.recurrent_mask.sum().detach().item())

    def reset_state(
        self, batch_size: int, device=None, dtype=None
    ) -> ModelState:
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        device = device or self.input_weight.device
        dtype = dtype or self.input_weight.dtype
        shape = (batch_size, self.n_neurons)
        zeros = lambda: torch.zeros(shape, device=device, dtype=dtype)
        return ModelState(zeros(), zeros(), zeros(), zeros())

    @torch.no_grad()
    def observe_homeostasis(self, rates: torch.Tensor) -> None:
        if not torch.isfinite(rates).all().item():
            raise NumericalInstabilityError("homeostasis received non-finite rates")
        momentum = self.cfg.homeostasis_momentum
        self.rate_ema.mul_(1.0 - momentum).add_(momentum * rates.to(self.rate_ema.dtype))

    @torch.no_grad()
    def homeostasis_step(self) -> dict[str, float]:
        error = self.rate_ema - self.target_rate
        delta = (self.cfg.homeostasis_lr * error).clamp(
            -self.cfg.homeostasis_max_step, self.cfg.homeostasis_max_step
        )
        self.threshold_offset.add_(delta).clamp_(
            self.cfg.threshold_offset_min, self.cfg.threshold_offset_max
        )
        return {
            "mean_abs_rate_error": error.abs().mean().detach().item(),
            "mean_offset": self.threshold_offset.mean().detach().item(),
        }

    def forward(
        self,
        inputs: torch.Tensor,
        state: Optional[ModelState] = None,
        track_eligibility: bool = False,
        working_trace: Optional[torch.Tensor] = None,
        fast_trace: Optional[torch.Tensor] = None,
    ) -> CoreOutput:
        if inputs.ndim != 3 or inputs.shape[2] != self.cfg.input_dim:
            raise ValueError(f"inputs must have shape (batch, steps, {self.cfg.input_dim})")
        batch_size, steps, _ = inputs.shape
        if batch_size < 1 or steps < 1:
            raise ValueError("batch and steps must be >= 1")
        if inputs.device != self.input_weight.device:
            raise ValueError("inputs and model must be on the same device")
        inputs = inputs.to(dtype=self.input_weight.dtype)
        if not torch.isfinite(inputs).all().item():
            raise NumericalInstabilityError("input contains NaN or Inf")
        state = self.reset_state(batch_size, inputs.device, inputs.dtype) if state is None else state
        expected_shape = (batch_size, self.n_neurons)
        state_values = (
            state.voltage, state.adaptation, state.refractory, state.spikes
        )
        if any(tensor.shape != expected_shape for tensor in state_values):
            raise ValueError(f"state tensors must all have shape {expected_shape}")
        if working_trace is None:
            working_trace = torch.zeros(
                batch_size, self.n_exc, device=inputs.device, dtype=inputs.dtype
            )
        if fast_trace is None:
            fast_trace = torch.zeros(
                batch_size, self.n_exc, device=inputs.device, dtype=inputs.dtype
            )
        if working_trace.shape != (batch_size, self.n_exc):
            raise ValueError(
                f"working_trace must have shape {(batch_size, self.n_exc)}"
            )
        if fast_trace.shape != (batch_size, self.n_exc):
            raise ValueError(f"fast_trace must have shape {(batch_size, self.n_exc)}")
        if any(
            tensor.device != inputs.device or tensor.dtype != inputs.dtype
            for tensor in (*state_values, working_trace, fast_trace)
        ):
            raise ValueError("state tensors must match input device and dtype")

        voltage, adaptation, refractory, previous_spikes = state_values
        weights = self.recurrent_weight()
        current_input = F.linear(inputs, self.input_weight, self.input_bias)
        alpha_e, rho_e = self.pop_e.decay_factors()
        alpha_i, rho_i = self.pop_i.decay_factors()
        alpha_fast = torch.cat((
            alpha_e.expand(self.n_exc),
            alpha_i.expand(self.n_inh),
        ))
        rho_fast = torch.cat((
            rho_e.expand(self.n_exc),
            rho_i.expand(self.n_inh),
        ))
        rho_slow = torch.full_like(
            rho_fast,
            math.exp(-self.cfg.dt / self.cfg.tau_adapt_slow[1]),
        )
        alpha_slow = torch.full_like(
            alpha_fast,
            math.exp(-self.cfg.dt / self.cfg.tau_mem_slow[1]),
        )
        alpha = torch.where(self.slow_mask, alpha_slow, alpha_fast)
        rho = torch.where(self.slow_mask, rho_slow, rho_fast)
        fast_trace_decay = self.cfg.readout_fast_decay
        slow_trace_decay = self.cfg.readout_slow_decay
        offset_e = self.threshold_offset[:self.n_exc]
        offset_i = self.threshold_offset[self.n_exc:]
        outputs = []
        spike_steps = []
        eligibility_input = eligibility_recurrent = None
        if track_eligibility:
            eligibility_input = torch.zeros(
                batch_size,
                self.n_neurons,
                self.cfg.input_dim,
                device=inputs.device,
                dtype=inputs.dtype,
            )
            eligibility_recurrent = torch.zeros(
                batch_size,
                self.n_neurons,
                self.n_neurons,
                device=inputs.device,
                dtype=inputs.dtype,
            )
        readout_trace = torch.zeros(
            batch_size, self.n_exc, device=inputs.device, dtype=inputs.dtype
        )
        max_abs_voltage = 0.0
        for step in range(steps):
            presynaptic = previous_spikes
            current = current_input[:, step] + F.linear(previous_spikes, weights)
            spike_e, voltage_e, adapt_e, refractory_e, raw_e = self.pop_e.step(
                current[:, :self.n_exc],
                voltage[:, :self.n_exc],
                adaptation[:, :self.n_exc],
                refractory[:, :self.n_exc],
                previous_spikes[:, :self.n_exc],
                alpha[:self.n_exc],
                rho[:self.n_exc],
                offset_e,
                self.slow_mask[:self.n_exc].to(inputs.dtype),
                self.cfg.beta_adapt_slow,
            )
            spike_i, voltage_i, adapt_i, refractory_i, raw_i = self.pop_i.step(
                current[:, self.n_exc:],
                voltage[:, self.n_exc:],
                adaptation[:, self.n_exc:],
                refractory[:, self.n_exc:],
                previous_spikes[:, self.n_exc:],
                alpha[self.n_exc:],
                rho[self.n_exc:],
                offset_i,
                self.slow_mask[self.n_exc:].to(inputs.dtype),
                self.cfg.beta_adapt_slow,
            )
            spikes = torch.cat((spike_e, spike_i), dim=1)
            raw_voltage = torch.cat((raw_e, raw_i), dim=1)
            if not torch.isfinite(raw_voltage).all().item():
                raise NumericalInstabilityError(f"non-finite membrane potential at step {step + 1}")
            step_max = raw_voltage.detach().abs().max().item()
            max_abs_voltage = max(max_abs_voltage, step_max)
            if step_max > self.cfg.explode_limit:
                raise NumericalInstabilityError(
                    f"membrane potential exploded at step {step + 1}: {step_max:.3g}"
                )
            voltage = torch.cat((voltage_e, voltage_i), dim=1)
            adaptation = torch.cat((adapt_e, adapt_i), dim=1)
            refractory = torch.cat((refractory_e, refractory_i), dim=1)
            previous_spikes = spikes
            spike_steps.append(spikes)
            if track_eligibility:
                threshold = self.cfg.v_threshold + self.threshold_offset + torch.cat((
                    (self.cfg.beta_adapt + self.cfg.beta_adapt_slow
                     * self.slow_mask[:self.n_exc].to(inputs.dtype)) * adapt_e,
                    (self.cfg.beta_adapt + self.cfg.beta_adapt_slow
                     * self.slow_mask[self.n_exc:].to(inputs.dtype)) * adapt_i,
                ), dim=1)
                pseudo_derivative = 1.0 / (
                    1.0 + self.cfg.surrogate_gamma
                    * (raw_voltage - threshold).abs()
                ).square()
                eligibility_input = (
                    self.cfg.eprop_decay * eligibility_input
                    + pseudo_derivative.unsqueeze(2)
                    * inputs[:, step].unsqueeze(1)
                )
                eligibility_recurrent = (
                    self.cfg.eprop_decay * eligibility_recurrent
                    + pseudo_derivative.unsqueeze(2)
                    * presynaptic.unsqueeze(1)
                )
            readout_trace = self.readout_kappa * readout_trace + spike_e
            fast_trace = (
                fast_trace_decay * fast_trace
                + (1.0 - fast_trace_decay) * spike_e
            )
            working_trace = (
                slow_trace_decay * working_trace
                + (1.0 - slow_trace_decay) * spike_e
            )
            output_step = self.readout(
                fast_trace if self.cfg.slow_fraction > 0 else readout_trace
            )
            if self.working_readout is not None:
                output_step = output_step + F.linear(
                    working_trace, self.working_readout
                )
            outputs.append(output_step)

        spikes = torch.stack(spike_steps, dim=1)
        rates = spikes.detach().mean(dim=1)
        readout = torch.stack(outputs, dim=1)
        for name, tensor in (
            ("spikes", spikes),
            ("readout", readout),
            ("voltage", voltage),
            ("adaptation", adaptation),
            ("working_trace", working_trace),
        ):
            if not torch.isfinite(tensor).all().item():
                raise NumericalInstabilityError(f"non-finite values in final {name}")
        if self.training and self.cfg.homeostasis_enabled:
            self.observe_homeostasis(rates.mean(dim=0))
        return CoreOutput(
            spikes=spikes,
            readout=readout,
            state=ModelState(voltage, adaptation, refractory, previous_spikes),
            rates=rates,
            stats={
                "max_abs_v": max_abs_voltage,
                "finite": True,
                "nan_count": 0,
                "inf_count": 0,
            },
            eligibility_input=(
                eligibility_input.detach() if eligibility_input is not None else None
            ),
            eligibility_recurrent=(
                eligibility_recurrent.detach()
                if eligibility_recurrent is not None else None
            ),
            readout_eligibility=(
                fast_trace.detach() if track_eligibility else None
            ),
            working_readout_eligibility=(
                working_trace.detach()
                if track_eligibility and self.working_readout is not None
                else None
            ),
            working_trace=working_trace.detach(),
            fast_trace=fast_trace.detach(),
        )

    def config_dict(self) -> dict:
        return asdict(self.cfg)
