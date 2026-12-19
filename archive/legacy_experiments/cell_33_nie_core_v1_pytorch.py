
"""
NIE Neural Core v1  --  recurrent E/I spiking core with ALIF neurons.

Single self-contained file (PyTorch only).  In Google Colab: paste into ONE cell and run;
the integrated test suite executes automatically and prints a PASS / FAIL / NOT RUN table.

Scope: neural core only.  No language, no plasticity rules, no memory modules, no growth.
Nothing here is evidence of intelligence; the learning smoke test only checks that the
gradient path and optimizer work.

Design decisions (brief)
------------------------
* Two explicit populations (E, I), each its own ALIFPopulation with its own learnable,
  heterogeneous time constants.  Recurrent matrix obeys Dale's law by construction:
  W[i, j] = sign_j * min(softplus(raw[i, j]), cap) * mask[i, j]   (j = presynaptic neuron).
* ALIF step (per neuron, dt in ms):
      alpha = exp(-dt / tau_mem), rho = exp(-dt / tau_adapt)
      a_t     = rho * a_{t-1} + (1 - rho) * z_{t-1}              (adaptation, bounded in [0, 1])
      theta_t = v_th + homeo_offset + beta * a_t                 (adaptive threshold)
      v_pre   = clamp(alpha * v_{t-1} + (1 - alpha) * I_t, +-v_clamp)
      z_t     = H(v_pre - theta_t)   forward: hard 0/1 spike, backward: surrogate derivative
      v_t     = v_pre - z_t * theta_t                            (soft reset)
  Optional refractory period (refractory_steps > 0).
* Surrogate derivative ("fast sigmoid", SuperSpike-style):  d z / d x = 1 / (1 + gamma * |x|)^2.
* tau = tau_min + (tau_max - tau_min) * sigmoid(raw): always inside [tau_min, tau_max], so
  exp(-dt / tau) is always finite and in (0, 1).
* Homeostasis is a separate module that only touches non-trainable buffers (per-neuron
  threshold offsets).  It is applied by an explicit call, never inside forward / backward.
* State is explicit (NIEState).  forward(state=None) always starts from zeros, so there is no
  hidden state to leak between sequences.
* Numerical failures raise NumericalInstabilityError.  Nothing is silently zeroed.
"""
from __future__ import annotations

import math
import time
import traceback
from dataclasses import dataclass, fields
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------------------------------------------------------------------
# 1. Configuration
# ----------------------------------------------------------------------------------------
class NIEConfigError(ValueError):
    """Raised for invalid configuration values."""


class NumericalInstabilityError(RuntimeError):
    """Raised when non-finite or exploding values are detected."""


@dataclass
class NIEConfig:
    # --- size -----------------------------------------------------------------------
    n_neurons: int = 128                 # total recurrent neurons (E + I)
    ei_ratio: float = 0.8                # fraction of excitatory neurons
    input_dim: int = 8
    output_dim: int = 4
    dt: float = 1.0                      # simulation step in ms
    # --- ALIF neuron ----------------------------------------------------------------
    v_threshold: float = 1.0             # fixed base threshold (not learnable)
    beta_adapt: float = 1.0              # threshold increase per unit adaptation (a in [0,1])
    tau_mem_e: Tuple[float, float] = (10.0, 60.0)      # (min, max) ms
    tau_mem_i: Tuple[float, float] = (5.0, 20.0)
    tau_adapt_e: Tuple[float, float] = (50.0, 400.0)
    tau_adapt_i: Tuple[float, float] = (20.0, 150.0)
    refractory_steps: int = 0            # 0 disables refractory behaviour
    surrogate_gamma: float = 5.0
    detach_reset: bool = True            # stop gradient through the reset term
    v_clamp: float = 20.0                # hard bound on |membrane| used in dynamics
    # --- connectivity ---------------------------------------------------------------
    connection_prob: float = 0.2
    recurrent_scale: float = 0.9         # target spectral radius of W at initialisation
    inh_exc_weight_ratio: Optional[float] = None   # None -> N_E / N_I (zero-mean balance)
    max_weight_factor: float = 5.0       # weight magnitude cap = factor * largest init magnitude
    input_gain: float = 6.0              # std of input current per unit-rms input
    # --- readout --------------------------------------------------------------------
    readout_from: str = "E"              # "E" or "all"
    readout_tau: float = 10.0            # ms, leaky trace applied to spikes before readout
    # --- homeostasis (non-gradient) -------------------------------------------------
    homeostasis_enabled: bool = True
    target_rate_e: float = 0.02          # spikes per step (0.02 = 20 Hz at dt = 1 ms)
    target_rate_i: float = 0.05
    homeostasis_lr: float = 5.0
    homeostasis_momentum: float = 0.1    # EMA weight for new rate observations
    homeostasis_max_step: float = 0.02   # max threshold-offset change per step() call
    threshold_offset_min: float = -0.8
    threshold_offset_max: float = 3.0
    track_homeostasis_in_eval: bool = False
    # --- stability ------------------------------------------------------------------
    finite_check_every: int = 32         # steps between in-loop checks (0 = only at the end)
    explode_limit: float = 1000.0        # raise if pre-clamp |membrane| exceeds this
    check_input_finite: bool = True
    # --- reproducibility / numerics -------------------------------------------------
    seed: Optional[int] = 0
    dtype: str = "float32"               # "float32" or "float64"

    def __post_init__(self) -> None:
        self.validate()

    @property
    def n_exc(self) -> int:
        return int(round(self.n_neurons * self.ei_ratio))

    @property
    def n_inh(self) -> int:
        return self.n_neurons - self.n_exc

    def validate(self) -> None:
        def req(cond: bool, msg: str) -> None:
            if not cond:
                raise NIEConfigError(msg)

        req(isinstance(self.n_neurons, int) and self.n_neurons >= 2, "n_neurons must be an int >= 2")
        req(0.0 < self.ei_ratio < 1.0, "ei_ratio must be in (0, 1)")
        req(self.n_exc >= 1 and self.n_inh >= 1,
            f"ei_ratio={self.ei_ratio} with n_neurons={self.n_neurons} leaves an empty population")
        req(self.input_dim >= 1 and self.output_dim >= 1, "input_dim and output_dim must be >= 1")
        req(self.dt > 0, "dt must be > 0")
        req(self.v_threshold > 0, "v_threshold must be > 0")
        req(self.beta_adapt >= 0, "beta_adapt must be >= 0")
        for name in ("tau_mem_e", "tau_mem_i", "tau_adapt_e", "tau_adapt_i"):
            lo, hi = getattr(self, name)
            req(lo > 0 and hi > lo, f"{name} must satisfy 0 < min < max, got {(lo, hi)}")
        req(self.readout_tau > 0, "readout_tau must be > 0")
        req(self.refractory_steps >= 0 and int(self.refractory_steps) == self.refractory_steps,
            "refractory_steps must be a non-negative int")
        req(self.surrogate_gamma > 0, "surrogate_gamma must be > 0")
        req(self.v_clamp > self.v_threshold, "v_clamp must exceed v_threshold")
        req(0.0 < self.connection_prob <= 1.0, "connection_prob must be in (0, 1]")
        req(self.recurrent_scale >= 0, "recurrent_scale must be >= 0")
        req(self.inh_exc_weight_ratio is None or self.inh_exc_weight_ratio > 0,
            "inh_exc_weight_ratio must be None or > 0")
        req(self.max_weight_factor >= 1.0, "max_weight_factor must be >= 1")
        req(self.input_gain > 0, "input_gain must be > 0")
        req(self.readout_from in ("E", "all"), "readout_from must be 'E' or 'all'")
        req(0.0 <= self.target_rate_e < 1.0 and 0.0 <= self.target_rate_i < 1.0,
            "target rates must be in [0, 1) spikes/step")
        req(self.homeostasis_lr >= 0 and 0.0 < self.homeostasis_momentum <= 1.0
            and self.homeostasis_max_step > 0, "invalid homeostasis rates")
        req(self.threshold_offset_min < self.threshold_offset_max, "threshold offset bounds invalid")
        req(self.v_threshold + self.threshold_offset_min > 0,
            "v_threshold + threshold_offset_min must stay > 0")
        req(self.finite_check_every >= 0, "finite_check_every must be >= 0")
        req(self.explode_limit > self.v_clamp, "explode_limit must exceed v_clamp")
        req(self.dtype in ("float32", "float64"), "dtype must be 'float32' or 'float64'")


# ----------------------------------------------------------------------------------------
# 2. Surrogate spike function
# ----------------------------------------------------------------------------------------
class SurrogateSpike(torch.autograd.Function):
    """Forward: Heaviside (hard 0/1 spikes).  Backward: 1 / (1 + gamma*|x|)^2 (fast sigmoid)."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, gamma: float) -> torch.Tensor:
        ctx.save_for_backward(x)
        ctx.gamma = float(gamma)
        return (x > 0).to(x.dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (x,) = ctx.saved_tensors
        surrogate = 1.0 / (1.0 + ctx.gamma * x.abs()) ** 2
        return grad_out * surrogate, None


def spike_fn(x: torch.Tensor, gamma: float) -> torch.Tensor:
    return SurrogateSpike.apply(x, gamma)


# ----------------------------------------------------------------------------------------
# helpers for bounded time constants
# ----------------------------------------------------------------------------------------
def _tau_from_raw(raw: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
    return lo + (hi - lo) * torch.sigmoid(raw)


def _raw_from_tau(tau: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
    frac = ((tau - lo) / (hi - lo)).clamp(1e-3, 1.0 - 1e-3)
    return torch.log(frac) - torch.log1p(-frac)


def _log_uniform(n: int, lo: float, hi: float, gen: torch.Generator) -> torch.Tensor:
    u = torch.rand(n, generator=gen)
    return torch.exp(math.log(lo) + u * (math.log(hi) - math.log(lo)))


# ----------------------------------------------------------------------------------------
# 3. ALIF population
# ----------------------------------------------------------------------------------------
class ALIFPopulation(nn.Module):
    """A population of ALIF neurons with learnable heterogeneous time constants."""

    def __init__(self, n: int, cfg: NIEConfig, tau_mem_range: Tuple[float, float],
                 tau_adapt_range: Tuple[float, float], gen: torch.Generator, name: str):
        super().__init__()
        self.n = n
        self.name = name
        self.dt = cfg.dt
        self.v_th = cfg.v_threshold
        self.beta = cfg.beta_adapt
        self.gamma = cfg.surrogate_gamma
        self.v_clamp = cfg.v_clamp
        self.refractory_steps = int(cfg.refractory_steps)
        self.detach_reset = cfg.detach_reset
        self.tau_mem_range = (float(tau_mem_range[0]), float(tau_mem_range[1]))
        self.tau_adapt_range = (float(tau_adapt_range[0]), float(tau_adapt_range[1]))
        tm = _log_uniform(n, *self.tau_mem_range, gen)
        ta = _log_uniform(n, *self.tau_adapt_range, gen)
        self.tau_mem_raw = nn.Parameter(_raw_from_tau(tm, *self.tau_mem_range))
        self.tau_adapt_raw = nn.Parameter(_raw_from_tau(ta, *self.tau_adapt_range))

    def tau_mem(self) -> torch.Tensor:
        return _tau_from_raw(self.tau_mem_raw, *self.tau_mem_range)

    def tau_adapt(self) -> torch.Tensor:
        return _tau_from_raw(self.tau_adapt_raw, *self.tau_adapt_range)

    def decay_factors(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """(alpha, rho), both in (0, 1); tau >= tau_min > 0 so exp() is always finite."""
        return torch.exp(-self.dt / self.tau_mem()), torch.exp(-self.dt / self.tau_adapt())

    def step(self, current: torch.Tensor, v: torch.Tensor, a: torch.Tensor, r: torch.Tensor,
             z_prev: torch.Tensor, alpha: torch.Tensor, rho: torch.Tensor,
             theta_offset: torch.Tensor):
        """One ALIF update.  Returns (z, v_new, a_new, r_new, theta, v_pre, v_pre_raw)."""
        a_new = rho * a + (1.0 - rho) * z_prev
        theta = self.v_th + theta_offset + self.beta * a_new
        v_pre_raw = alpha * v + (1.0 - alpha) * current
        v_pre = v_pre_raw.clamp(-self.v_clamp, self.v_clamp)
        z = spike_fn(v_pre - theta, self.gamma)
        if self.refractory_steps > 0:
            z = z * (r <= 0).to(z.dtype)
        z_reset = z.detach() if self.detach_reset else z
        v_new = v_pre - z_reset * theta
        if self.refractory_steps > 0:
            r_new = torch.where(z.detach() > 0.5,
                                torch.full_like(r, float(self.refractory_steps)),
                                (r - 1.0).clamp(min=0.0))
        else:
            r_new = r
        return z, v_new, a_new, r_new, theta, v_pre, v_pre_raw


# ----------------------------------------------------------------------------------------
# 4. State, outputs
# ----------------------------------------------------------------------------------------
@dataclass
class NIEState:
    """Complete temporal state of the core (explicit, so resets are trivial and auditable)."""
    v_e: torch.Tensor
    v_i: torch.Tensor
    a_e: torch.Tensor
    a_i: torch.Tensor
    r_e: torch.Tensor
    r_i: torch.Tensor
    z_e: torch.Tensor
    z_i: torch.Tensor
    trace: torch.Tensor

    def _map(self, fn) -> "NIEState":
        return NIEState(**{f.name: fn(getattr(self, f.name)) for f in fields(self)})

    def detach(self) -> "NIEState":
        return self._map(lambda t: t.detach())

    def clone(self) -> "NIEState":
        return self._map(lambda t: t.clone())

    def to(self, *args, **kwargs) -> "NIEState":
        return self._map(lambda t: t.to(*args, **kwargs))

    @property
    def batch_size(self) -> int:
        return self.v_e.shape[0]

    def tensors(self) -> Dict[str, torch.Tensor]:
        return {f.name: getattr(self, f.name) for f in fields(self)}


@dataclass
class NIEActivity:
    """Per-timestep internal activity.  Spikes keep their autograd graph (usable in
    regularisers / predictive losses); membrane, threshold and adaptation are detached."""
    spikes_e: torch.Tensor      # (B, T, N_E)
    spikes_i: torch.Tensor      # (B, T, N_I)
    v_e: torch.Tensor           # membrane potential at decision time (pre-reset)
    v_i: torch.Tensor
    theta_e: torch.Tensor       # effective threshold
    theta_i: torch.Tensor
    a_e: torch.Tensor           # adaptation variable
    a_i: torch.Tensor
    valid: torch.Tensor         # (B, T) bool; False for padded steps


@dataclass
class NIEOutput:
    readout: torch.Tensor                 # (B, T, output_dim); zeros at padded steps
    state: NIEState                       # final state (held at the last valid step per sample)
    rates: torch.Tensor                   # (B, N) spikes/step over valid steps, E first then I
    stats: Dict[str, float]               # max_abs_v, clamp_fraction, n_valid_steps
    activity: Optional[NIEActivity] = None


# ----------------------------------------------------------------------------------------
# 5. Homeostasis (non-gradient)
# ----------------------------------------------------------------------------------------
class Homeostasis(nn.Module):
    """Per-neuron firing-rate tracking and bounded threshold-offset regulation.
    Only touches its own buffers; never any nn.Parameter."""

    def __init__(self, cfg: NIEConfig):
        super().__init__()
        n, ne = cfg.n_neurons, cfg.n_exc
        target = torch.empty(n)
        target[:ne] = cfg.target_rate_e
        target[ne:] = cfg.target_rate_i
        self.register_buffer("target_rate", target)
        self.register_buffer("rate_ema", target.clone())
        self.register_buffer("theta_offset", torch.zeros(n))
        self.register_buffer("n_observed", torch.zeros((), dtype=torch.long))
        self.lr = cfg.homeostasis_lr
        self.momentum = cfg.homeostasis_momentum
        self.max_step = cfg.homeostasis_max_step
        self.lo = cfg.threshold_offset_min
        self.hi = cfg.threshold_offset_max

    @torch.no_grad()
    def observe(self, rate_batch: torch.Tensor) -> None:
        if not bool(torch.isfinite(rate_batch).all()):
            raise NumericalInstabilityError("Homeostasis.observe received non-finite firing rates")
        rate_batch = rate_batch.to(self.rate_ema.dtype)
        self.rate_ema.mul_(1.0 - self.momentum).add_(self.momentum * rate_batch)
        self.n_observed.add_(1)

    @torch.no_grad()
    def step(self) -> Dict[str, float]:
        """Raise thresholds of neurons above target, lower those below; bounded."""
        err = self.rate_ema - self.target_rate
        delta = (self.lr * err).clamp(-self.max_step, self.max_step)
        self.theta_offset.add_(delta).clamp_(self.lo, self.hi)
        return {"mean_abs_rate_error": float(err.abs().mean()),
                "mean_offset": float(self.theta_offset.mean()),
                "saturation_fraction": self.saturation_fraction()}

    @torch.no_grad()
    def saturation_fraction(self) -> float:
        at_bound = (self.theta_offset <= self.lo + 1e-9) | (self.theta_offset >= self.hi - 1e-9)
        return float(at_bound.to(torch.float32).mean())

    @torch.no_grad()
    def reset(self) -> None:
        self.theta_offset.zero_()
        self.rate_ema.copy_(self.target_rate)
        self.n_observed.zero_()


# ----------------------------------------------------------------------------------------
# 6. The E/I recurrent core
# ----------------------------------------------------------------------------------------
class NIECore(nn.Module):
    def __init__(self, cfg: NIEConfig):
        super().__init__()
        cfg.validate()
        self.cfg = cfg
        N, NE, NI, D = cfg.n_neurons, cfg.n_exc, cfg.n_inh, cfg.input_dim
        self.N, self.NE, self.NI = N, NE, NI

        gen = torch.Generator(device="cpu")
        if cfg.seed is None:
            gen.seed()
        else:
            gen.manual_seed(int(cfg.seed))

        # input projection (free-sign) and per-neuron bias
        self.w_in = nn.Parameter(torch.randn(N, D, generator=gen) * (cfg.input_gain / math.sqrt(D)))
        self.bias = nn.Parameter(torch.zeros(N))

        # recurrent weights with Dale's law: sign by presynaptic neuron, magnitude via softplus
        sign = torch.cat([torch.ones(NE), -torch.ones(NI)])
        mask = (torch.rand(N, N, generator=gen) < cfg.connection_prob).to(torch.float32)
        mask.fill_diagonal_(0.0)
        if float(mask.sum()) == 0.0:
            raise NIEConfigError("connection_prob produced an empty recurrent mask; increase it")
        ratio = cfg.inh_exc_weight_ratio if cfg.inh_exc_weight_ratio is not None else NE / NI
        col_scale = torch.cat([torch.ones(NE), torch.full((NI,), float(ratio))])
        mags = torch.randn(N, N, generator=gen).abs() * col_scale.unsqueeze(0) * mask
        r0 = self._radius_estimate(mags, sign)
        if r0 <= 0:
            raise NIEConfigError("recurrent matrix has zero spectral radius; cannot scale")
        mags = mags * (cfg.recurrent_scale / r0)
        self.w_cap = float(cfg.max_weight_factor * max(float(mags.max()), 1e-6))
        mags_safe = mags.clamp(min=1e-6, max=20.0)
        self.w_rec_raw = nn.Parameter(torch.log(torch.expm1(mags_safe)))
        self.register_buffer("rec_sign", sign)
        self.register_buffer("rec_mask", mask)

        self.pop_e = ALIFPopulation(NE, cfg, cfg.tau_mem_e, cfg.tau_adapt_e, gen, "E")
        self.pop_i = ALIFPopulation(NI, cfg, cfg.tau_mem_i, cfg.tau_adapt_i, gen, "I")

        self.readout_from_E = cfg.readout_from == "E"
        self.n_readout_in = NE if self.readout_from_E else N
        self.readout_kappa = math.exp(-cfg.dt / cfg.readout_tau)
        self.readout = nn.Linear(self.n_readout_in, cfg.output_dim)
        with torch.no_grad():
            self.readout.weight.copy_(torch.randn(cfg.output_dim, self.n_readout_in, generator=gen)
                                      / math.sqrt(self.n_readout_in))
            self.readout.bias.zero_()

        self.homeostasis = Homeostasis(cfg)
        self.to(dtype=getattr(torch, cfg.dtype))

    # ---------------- construction helpers -------------------------------------------
    @staticmethod
    def _radius_estimate(mags: torch.Tensor, sign: torch.Tensor) -> float:
        n = mags.shape[0]
        w = sign.unsqueeze(0) * mags
        if n <= 1024:
            return float(torch.linalg.eigvals(w.double()).abs().max())
        return float(torch.sqrt((mags ** 2).sum(dim=1).mean()))   # circular-law estimate

    # ---------------- weights / diagnostics ------------------------------------------
    def recurrent_weight(self) -> torch.Tensor:
        """Effective (N, N) matrix, W[target, source]; E columns >= 0, I columns <= 0, zero diagonal."""
        mag = F.softplus(self.w_rec_raw).clamp(max=self.w_cap)
        return mag * self.rec_mask * self.rec_sign.unsqueeze(0)

    @torch.no_grad()
    def recurrent_spectral_radius(self) -> float:
        return float(torch.linalg.eigvals(self.recurrent_weight().detach().cpu().double()).abs().max())

    def time_constants(self) -> Dict[str, torch.Tensor]:
        return {"tau_mem_e": self.pop_e.tau_mem().detach(), "tau_mem_i": self.pop_i.tau_mem().detach(),
                "tau_adapt_e": self.pop_e.tau_adapt().detach(), "tau_adapt_i": self.pop_i.tau_adapt().detach()}

    def parameter_groups(self) -> Dict[str, List[nn.Parameter]]:
        """Slow, gradient-trained parameters grouped by role (for per-group learning rates).
        Future fast-plasticity state must live outside these groups."""
        return {"input": [self.w_in, self.bias],
                "recurrent": [self.w_rec_raw],
                "time_constants": [self.pop_e.tau_mem_raw, self.pop_e.tau_adapt_raw,
                                   self.pop_i.tau_mem_raw, self.pop_i.tau_adapt_raw],
                "readout": [self.readout.weight, self.readout.bias]}

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    # ---------------- state -----------------------------------------------------------
    def init_state(self, batch_size: int, device=None, dtype=None) -> NIEState:
        device = device if device is not None else self.w_in.device
        dtype = dtype if dtype is not None else self.w_in.dtype

        def z(n: int) -> torch.Tensor:
            return torch.zeros(batch_size, n, device=device, dtype=dtype)

        return NIEState(v_e=z(self.NE), v_i=z(self.NI), a_e=z(self.NE), a_i=z(self.NI),
                        r_e=z(self.NE), r_i=z(self.NI), z_e=z(self.NE), z_i=z(self.NI),
                        trace=z(self.n_readout_in))

    def _validate_state(self, st: NIEState, B: int, x: torch.Tensor) -> None:
        expected = {"v_e": self.NE, "v_i": self.NI, "a_e": self.NE, "a_i": self.NI, "r_e": self.NE,
                    "r_i": self.NI, "z_e": self.NE, "z_i": self.NI, "trace": self.n_readout_in}
        for name, t in st.tensors().items():
            if tuple(t.shape) != (B, expected[name]):
                raise ValueError(f"state.{name} has shape {tuple(t.shape)}, expected {(B, expected[name])}")
            if t.device != x.device or t.dtype != self.w_in.dtype:
                raise ValueError(f"state.{name} must be on {x.device} with dtype {self.w_in.dtype}")

    # ---------------- stability checks ------------------------------------------------
    def _check_running(self, max_abs_v: torch.Tensor, step: int) -> None:
        val = float(max_abs_v)
        if not math.isfinite(val):
            raise NumericalInstabilityError(
                f"NIECore: non-finite membrane potential detected by step {step}. "
                "No values were replaced. Check input amplitude, recurrent_scale and time constants.")
        if val > self.cfg.explode_limit:
            raise NumericalInstabilityError(
                f"NIECore: membrane potential exploded (max |v| = {val:.3g} > explode_limit = "
                f"{self.cfg.explode_limit:g}) by step {step}. Reduce input amplitude / input_gain / "
                "recurrent_scale, or raise explode_limit deliberately.")

    # ---------------- forward -----------------------------------------------------------
    def forward(self, x: torch.Tensor, state: Optional[NIEState] = None,
                lengths: Optional[torch.Tensor] = None, return_activity: bool = False,
                track_homeostasis: Optional[bool] = None) -> NIEOutput:
        cfg = self.cfg
        if x.dim() != 3 or x.shape[2] != cfg.input_dim:
            raise ValueError(f"x must have shape (B, T, {cfg.input_dim}), got {tuple(x.shape)}")
        B, T, _ = x.shape
        if T < 1 or B < 1:
            raise ValueError("x must have B >= 1 and T >= 1")
        if x.device != self.w_in.device:
            raise ValueError(f"x is on {x.device} but the model is on {self.w_in.device}")
        dtype = self.w_in.dtype
        x = x.to(dtype)
        if cfg.check_input_finite and not bool(torch.isfinite(x).all()):
            raise NumericalInstabilityError("NIECore: input contains NaN or Inf (not modified or masked)")
        if lengths is not None:
            lengths = lengths.to(device=x.device, dtype=torch.long)
            if lengths.shape != (B,) or int(lengths.min()) < 0 or int(lengths.max()) > T:
                raise ValueError("lengths must have shape (B,) with 0 <= length <= T")
            valid_bt = torch.arange(T, device=x.device).unsqueeze(0) < lengths.unsqueeze(1)
        else:
            valid_bt = None

        if state is None:
            state = self.init_state(B, device=x.device, dtype=dtype)
        else:
            self._validate_state(state, B, x)

        NE, NI, N = self.NE, self.NI, self.N
        W = self.recurrent_weight()
        alpha_e, rho_e = self.pop_e.decay_factors()
        alpha_i, rho_i = self.pop_i.decay_factors()
        offset = self.homeostasis.theta_offset.detach().clone()
        off_e, off_i = offset[:NE], offset[NE:]
        i_in = F.linear(x, self.w_in, self.bias)          # (B, T, N) all input currents at once

        ve, vi, ae, ai = state.v_e, state.v_i, state.a_e, state.a_i
        re, ri, ze, zi, tr = state.r_e, state.r_i, state.z_e, state.z_i, state.trace
        z_all = torch.cat([ze, zi], dim=1)

        spk_e = torch.zeros(B, NE, device=x.device, dtype=dtype)
        spk_i = torch.zeros(B, NI, device=x.device, dtype=dtype)
        max_abs_v = torch.zeros((), device=x.device, dtype=dtype)
        n_clamped = torch.zeros((), device=x.device, dtype=dtype)
        outs: List[torch.Tensor] = []
        rec = {k: [] for k in ("se", "si", "ve", "vi", "te", "ti", "ae", "ai")} if return_activity else None

        for t in range(T):
            cur = i_in[:, t] + F.linear(z_all, W)
            z_e, ve_n, ae_n, re_n, th_e, vp_e, vr_e = self.pop_e.step(
                cur[:, :NE], ve, ae, re, ze, alpha_e, rho_e, off_e)
            z_i, vi_n, ai_n, ri_n, th_i, vp_i, vr_i = self.pop_i.step(
                cur[:, NE:], vi, ai, ri, zi, alpha_i, rho_i, off_i)
            zsel = z_e if self.readout_from_E else torch.cat([z_e, z_i], dim=1)
            tr_n = self.readout_kappa * tr + zsel

            abs_e, abs_i = vr_e.abs(), vr_i.abs()
            if valid_bt is None:
                vf = None
                step_max = torch.maximum(abs_e.max(), abs_i.max())
                n_clamped = n_clamped + (abs_e > self.pop_e.v_clamp).to(dtype).sum() \
                    + (abs_i > self.pop_i.v_clamp).to(dtype).sum()
                ve, vi, ae, ai, re, ri, ze, zi, tr = ve_n, vi_n, ae_n, ai_n, re_n, ri_n, z_e, z_i, tr_n
                spk_e = spk_e + z_e.detach()
                spk_i = spk_i + z_i.detach()
                y_t = self.readout(tr)
            else:
                vb = valid_bt[:, t].unsqueeze(1)
                vf = vb.to(dtype)
                step_max = torch.maximum((abs_e * vf).max(), (abs_i * vf).max())
                n_clamped = n_clamped + ((abs_e > self.pop_e.v_clamp).to(dtype) * vf).sum() \
                    + ((abs_i > self.pop_i.v_clamp).to(dtype) * vf).sum()
                ve, vi = torch.where(vb, ve_n, ve), torch.where(vb, vi_n, vi)
                ae, ai = torch.where(vb, ae_n, ae), torch.where(vb, ai_n, ai)
                re, ri = torch.where(vb, re_n, re), torch.where(vb, ri_n, ri)
                ze, zi = torch.where(vb, z_e, ze), torch.where(vb, z_i, zi)
                tr = torch.where(vb, tr_n, tr)
                spk_e = spk_e + z_e.detach() * vf
                spk_i = spk_i + z_i.detach() * vf
                y_t = self.readout(tr) * vf
            max_abs_v = torch.maximum(max_abs_v, step_max.detach())
            z_all = torch.cat([ze, zi], dim=1)
            outs.append(y_t)

            if rec is not None:
                m = (lambda q: q.detach()) if vf is None else (lambda q: q.detach() * vf)
                rec["se"].append(z_e if vf is None else z_e * vf)
                rec["si"].append(z_i if vf is None else z_i * vf)
                rec["ve"].append(m(vp_e)); rec["vi"].append(m(vp_i))
                rec["te"].append(m(th_e)); rec["ti"].append(m(th_i))
                rec["ae"].append(m(ae_n)); rec["ai"].append(m(ai_n))

            if cfg.finite_check_every > 0 and (t + 1) % cfg.finite_check_every == 0:
                self._check_running(max_abs_v, t + 1)

        self._check_running(max_abs_v, T)
        readout = torch.stack(outs, dim=1)
        if not bool(torch.isfinite(readout).all()):
            raise NumericalInstabilityError("NIECore: non-finite readout produced (no values replaced)")
        for name, tns in (("v_e", ve), ("v_i", vi), ("a_e", ae), ("a_i", ai), ("trace", tr)):
            if not bool(torch.isfinite(tns).all()):
                raise NumericalInstabilityError(f"NIECore: non-finite final state '{name}'")

        n_valid = (valid_bt.sum(dim=1) if valid_bt is not None
                   else torch.full((B,), T, device=x.device, dtype=torch.long)).to(dtype)
        spk = torch.cat([spk_e, spk_i], dim=1)
        rates = spk / n_valid.clamp(min=1.0).unsqueeze(1)
        total_valid = float(n_valid.sum())
        stats = {"max_abs_v": float(max_abs_v),
                 "clamp_fraction": float(n_clamped) / max(total_valid * N, 1.0),
                 "n_valid_steps": int(total_valid)}

        do_track = track_homeostasis
        if do_track is None:
            do_track = cfg.homeostasis_enabled and (self.training or cfg.track_homeostasis_in_eval)
        if do_track and total_valid > 0:
            self.homeostasis.observe(spk.sum(dim=0) / total_valid)

        new_state = NIEState(v_e=ve, v_i=vi, a_e=ae, a_i=ai, r_e=re, r_i=ri, z_e=ze, z_i=zi, trace=tr)
        activity = None
        if rec is not None:
            activity = NIEActivity(
                spikes_e=torch.stack(rec["se"], 1), spikes_i=torch.stack(rec["si"], 1),
                v_e=torch.stack(rec["ve"], 1), v_i=torch.stack(rec["vi"], 1),
                theta_e=torch.stack(rec["te"], 1), theta_i=torch.stack(rec["ti"], 1),
                a_e=torch.stack(rec["ae"], 1), a_i=torch.stack(rec["ai"], 1),
                valid=valid_bt if valid_bt is not None
                else torch.ones(B, T, dtype=torch.bool, device=x.device))
        return NIEOutput(readout=readout, state=new_state, rates=rates.detach(),
                         stats=stats, activity=activity)

    def homeostasis_step(self) -> Dict[str, float]:
        """Explicit, non-gradient homeostatic update (call after optimizer.step())."""
        return self.homeostasis.step()


# ----------------------------------------------------------------------------------------
# 7. Integrity validation
# ----------------------------------------------------------------------------------------
@dataclass
class IntegrityReport:
    finite: bool
    spikes_binary: Optional[bool]
    max_abs_v: float
    clamp_fraction: float
    dead_fraction_e: float
    dead_fraction_i: float
    saturated_fraction: float
    mean_rate_e: float
    mean_rate_i: float
    homeostasis_saturation: float
    issues: List[str]

    @property
    def ok(self) -> bool:
        return not self.issues


def validate_output(core: NIECore, out: NIEOutput, saturation_rate: float = 0.5,
                    max_clamp_fraction: float = 0.05, max_dead_fraction: float = 0.95) -> IntegrityReport:
    """Non-raising integrity report on one forward result."""
    NE = core.NE
    issues: List[str] = []
    finite = bool(torch.isfinite(out.readout).all()) and all(
        bool(torch.isfinite(t).all()) for t in out.state.tensors().values())
    if not finite:
        issues.append("non-finite values in readout or state")
    binary: Optional[bool] = None
    if out.activity is not None:
        s = torch.cat([out.activity.spikes_e, out.activity.spikes_i], dim=2)
        binary = bool(((s == 0) | (s == 1)).all())
        if not binary:
            issues.append("spikes are not exactly 0/1")
    rate = out.rates.mean(dim=0)
    dead_e = float((rate[:NE] == 0).to(torch.float32).mean())
    dead_i = float((rate[NE:] == 0).to(torch.float32).mean())
    sat = float((rate > saturation_rate).to(torch.float32).mean())
    if sat > 0:
        issues.append(f"{sat:.0%} of neurons fire above {saturation_rate} spikes/step")
    if dead_e > max_dead_fraction or dead_i > max_dead_fraction:
        issues.append(f"population nearly silent (dead E={dead_e:.0%}, I={dead_i:.0%})")
    if out.stats["clamp_fraction"] > max_clamp_fraction:
        issues.append(f"membrane clamp active for {out.stats['clamp_fraction']:.1%} of neuron-steps")
    return IntegrityReport(finite, binary, out.stats["max_abs_v"], out.stats["clamp_fraction"],
                           dead_e, dead_i, sat, float(rate[:NE].mean()), float(rate[NE:].mean()),
                           core.homeostasis.saturation_fraction(), issues)


# ========================================================================================
# 8. TESTS  (run automatically when the file is executed as a script / Colab cell)
# ========================================================================================
def _sine_batch(B: int, T: int, D: int, seed: int = 1, dtype=torch.float32) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    f = torch.linspace(0.02, 0.1, D)
    ph = torch.rand(B, D, generator=g) * 2 * math.pi
    t = torch.arange(T, dtype=torch.float32).view(1, T, 1)
    return torch.sin(2 * math.pi * f.view(1, 1, D) * t + ph.unsqueeze(1)).to(dtype)


def _mk(**kw) -> NIECore:
    return NIECore(NIEConfig(**kw))


def _expect_raises(exc, fn) -> str:
    try:
        fn()
    except exc as e:
        return str(e)[:80]
    raise AssertionError(f"{exc.__name__} was not raised")


# ---- A. construction ----------------------------------------------------------------
def test_A1_construction_and_shapes():
    c = _mk()
    N, NE, NI = c.N, c.NE, c.NI
    assert (N, NE, NI) == (128, 102, 26), (N, NE, NI)
    assert c.w_in.shape == (N, 8) and c.w_rec_raw.shape == (N, N)
    assert c.recurrent_weight().shape == (N, N)
    assert c.readout.weight.shape == (4, NE)
    st = c.init_state(3)
    assert st.v_e.shape == (3, NE) and st.trace.shape == (3, NE)
    return f"N={N} (E={NE}, I={NI}), trainable params={c.count_parameters()}"


def test_A2_config_validation():
    bad = [dict(n_neurons=1), dict(ei_ratio=0.0), dict(ei_ratio=1.0), dict(dt=0.0),
           dict(tau_mem_e=(10.0, 5.0)), dict(tau_adapt_i=(-1.0, 5.0)), dict(connection_prob=0.0),
           dict(readout_from="x"), dict(dtype="float16"), dict(v_clamp=0.5),
           dict(n_neurons=3, ei_ratio=0.9)]
    for kw in bad:
        _expect_raises(NIEConfigError, lambda kw=kw: NIEConfig(**kw))
    return f"{len(bad)} invalid configs rejected"


def test_A3_dale_law_and_weights():
    c = _mk()
    W = c.recurrent_weight().detach()
    NE = c.NE
    assert (W[:, :NE] >= 0).all(), "excitatory columns must be >= 0"
    assert (W[:, NE:] <= 0).all(), "inhibitory columns must be <= 0"
    assert (W.diagonal() == 0).all(), "no self connections"
    assert (W[:, NE:] < 0).any() and (W[:, :NE] > 0).any()
    rad = c.recurrent_spectral_radius()
    assert abs(rad - c.cfg.recurrent_scale) < 0.05 * c.cfg.recurrent_scale + 1e-3, rad
    return f"spectral radius at init = {rad:.3f} (target {c.cfg.recurrent_scale})"


def test_A4_heterogeneous_time_constants():
    c = _mk()
    tc = c.time_constants()
    cfg = c.cfg
    for name, rng in (("tau_mem_e", cfg.tau_mem_e), ("tau_mem_i", cfg.tau_mem_i),
                      ("tau_adapt_e", cfg.tau_adapt_e), ("tau_adapt_i", cfg.tau_adapt_i)):
        t = tc[name]
        assert torch.isfinite(t).all() and (t >= rng[0]).all() and (t <= rng[1]).all(), name
        assert t.std() > 0.1 * (rng[1] - rng[0]) * 0.1, f"{name} not heterogeneous"
        assert len(torch.unique(t)) > len(t) // 2
    a, r = c.pop_e.decay_factors()
    assert ((a > 0) & (a < 1)).all() and ((r > 0) & (r < 1)).all()
    return "all taus inside bounds, distinct values, decay factors in (0,1)"


# ---- B. forward ---------------------------------------------------------------------
def test_B1_single_and_multi_step_and_batches():
    c = _mk()
    for B, T in ((1, 1), (1, 20), (3, 1), (3, 17), (8, 40)):
        out = c(_sine_batch(B, T, 8))
        assert out.readout.shape == (B, T, 4), out.readout.shape
        assert out.rates.shape == (B, c.N)
        assert out.state.batch_size == B
    return "shapes OK for (B,T) in [(1,1),(1,20),(3,1),(3,17),(8,40)]"


def test_B2_variable_lengths():
    c = _mk(dtype="float64")
    c.eval()
    T = 40
    x = _sine_batch(2, T, 8, dtype=torch.float64)
    lengths = torch.tensor([T, 25])
    x_pad = x.clone()
    x_pad[1, 25:] = 0.0
    out = c(x_pad, lengths=lengths, return_activity=True)
    assert (out.readout[1, 25:] == 0).all(), "padded outputs must be zero"
    assert (out.activity.spikes_e[1, 25:] == 0).all() and (out.activity.spikes_i[1, 25:] == 0).all()
    solo = c(x[1:2, :25])
    assert torch.allclose(out.readout[1, :25], solo.readout[0], atol=1e-8), "padded != solo run"
    for k, v in solo.state.tensors().items():
        assert torch.allclose(out.state.tensors()[k][1], v[0], atol=1e-8), f"state {k} not held"
    assert torch.allclose(out.rates[1], solo.rates[0], atol=1e-10), "rates must use valid steps only"
    zero_len = c(x, lengths=torch.tensor([T, 0]))
    assert (zero_len.readout[1] == 0).all()
    return "padding masked, final state held at last valid step, equals solo run"


# ---- C. dynamics --------------------------------------------------------------------
def test_C1_hand_computed_step():
    c = _mk(dtype="float64")
    pop = c.pop_e
    alpha, rho = pop.decay_factors()
    n = pop.n
    cur = torch.full((1, n), 30.0, dtype=torch.float64)
    zero = torch.zeros(1, n, dtype=torch.float64)
    z, v_new, a_new, r_new, theta, v_pre, _ = pop.step(cur, zero, zero, zero, zero, alpha, rho, torch.zeros(n, dtype=torch.float64))
    exp_v = (1 - alpha) * 30.0
    assert torch.allclose(v_pre[0], exp_v), "membrane update mismatch"
    assert torch.allclose(theta[0], torch.full((n,), 1.0, dtype=torch.float64)), "theta at a=0 must be v_th"
    exp_z = (exp_v > 1.0).to(torch.float64)
    assert torch.equal(z[0], exp_z), "spike decision mismatch"
    assert torch.allclose(v_new[0], exp_v - exp_z * 1.0), "soft reset mismatch"
    assert (a_new == 0).all(), "adaptation uses previous spike (zero here)"
    z_prev = torch.ones(1, n, dtype=torch.float64)
    _, _, a2, _, th2, _, _ = pop.step(cur, zero, zero, zero, z_prev, alpha, rho, torch.zeros(n, dtype=torch.float64))
    assert torch.allclose(a2[0], 1 - rho), "adaptation update mismatch"
    assert torch.allclose(th2[0], 1.0 + pop.beta * (1 - rho)), "adaptive threshold mismatch"
    return f"ALIF update matches closed form ({int(exp_z.sum())}/{n} neurons spike on step 1)"


def test_C2_populations_spike_discrete_and_adapt():
    c = _mk()
    c.eval()
    out = c(_sine_batch(8, 200, 8), return_activity=True)
    act = out.activity
    for name, s in (("E", act.spikes_e), ("I", act.spikes_i)):
        assert ((s == 0) | (s == 1)).all(), f"{name} spikes not discrete"
        assert s.sum() > 0, f"{name} population never spiked"
    assert act.v_e.std(dim=1).mean() > 1e-3, "membrane potential does not evolve"
    base = c.cfg.v_threshold
    assert act.theta_e.max() > base + 1e-3, "adaptive threshold never increased in E"
    assert act.theta_i.max() > base + 1e-3, "adaptive threshold never increased in I"
    assert (act.a_e >= 0).all() and (act.a_e <= 1 + 1e-6).all(), "adaptation must stay in [0,1]"
    rep = validate_output(c, out)
    return (f"E rate={rep.mean_rate_e:.4f}, I rate={rep.mean_rate_i:.4f} spikes/step, "
            f"max theta_E={float(act.theta_e.max()):.3f}, issues={rep.issues}")


def test_C3_refractory():
    c = _mk(refractory_steps=3)
    c.eval()
    out = c(_sine_batch(4, 150, 8), return_activity=True)
    s = out.activity.spikes_e
    assert s.sum() > 0
    gap_violations = 0
    for k in range(1, 4):   # a spike at t must forbid spikes at t+1..t+3
        gap_violations += int(((s[:, :-k] == 1) & (s[:, k:] == 1)).sum())
    assert gap_violations == 0, f"{gap_violations} refractory violations"
    return "no spikes within 3 steps of a previous spike (E population)"


def test_C4_surrogate_function():
    x = torch.tensor([-2.0, -0.5, -1e-3, 0.0, 1e-3, 0.5, 2.0], dtype=torch.float64, requires_grad=True)
    gamma = 5.0
    y = spike_fn(x, gamma)
    assert set(y.detach().tolist()) <= {0.0, 1.0}
    assert y.detach().tolist() == [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0]
    y.sum().backward()
    expected = 1.0 / (1.0 + gamma * x.detach().abs()) ** 2
    assert torch.allclose(x.grad, expected), "surrogate derivative mismatch"
    return "forward is Heaviside; backward equals 1/(1+gamma|x|)^2"


# ---- D. gradients -------------------------------------------------------------------
def _grad_setup(**kw):
    c = _mk(**kw)
    c.train()
    x = _sine_batch(6, 60, 8).requires_grad_(True)
    tgt = torch.randn(6, 60, 4, generator=torch.Generator().manual_seed(5))
    out = c(x)
    loss = F.mse_loss(out.readout, tgt)
    loss.backward()
    return c, x, loss, out


def test_D1_gradients_finite_and_present():
    c, x, loss, out = _grad_setup()
    assert torch.isfinite(loss)
    report = []
    for group, params in c.parameter_groups().items():
        for p in params:
            assert p.grad is not None, f"{group}: no gradient"
            assert torch.isfinite(p.grad).all(), f"{group}: non-finite gradient"
    pops = {"tau_mem_e": c.pop_e.tau_mem_raw, "tau_adapt_e": c.pop_e.tau_adapt_raw,
            "tau_mem_i": c.pop_i.tau_mem_raw, "tau_adapt_i": c.pop_i.tau_adapt_raw}
    for name, p in pops.items():
        gn = float(p.grad.norm())
        assert gn > 0, f"{name} received zero gradient"
        report.append(f"{name}={gn:.2e}")
    assert float(c.w_rec_raw.grad.norm()) > 0, "recurrent weights received zero gradient"
    assert float(c.w_in.grad.norm()) > 0, "input weights received zero gradient"
    masked = c.w_rec_raw.grad[c.rec_mask == 0]
    assert (masked == 0).all(), "gradient leaked into masked (non-existent) synapses"
    assert x.grad is not None and float(x.grad[:, 0].abs().sum()) > 0, "no gradient to first timestep input"
    return "grad norms: " + ", ".join(report) + f", w_rec={float(c.w_rec_raw.grad.norm()):.2e}"


def test_D2_gradient_flows_through_adaptation_and_time():
    c, x, loss, out = _grad_setup()
    # gradient from the LAST output must reach the FIRST input (needs the recurrent/temporal path)
    c.zero_grad()
    x2 = _sine_batch(4, 60, 8).requires_grad_(True)
    o = c(x2)
    o.readout[:, -1].sum().backward()
    g_first = float(x2.grad[:, :10].abs().sum())
    assert g_first > 0, "no gradient from final output to early inputs (temporal path broken)"
    return f"|d y_T / d x_(0..9)| = {g_first:.3e}"


# ---- E. reset / determinism ---------------------------------------------------------
def test_E1_reset_and_no_leak():
    c = _mk(dtype="float64")
    c.eval()
    xa = _sine_batch(3, 50, 8, seed=11, dtype=torch.float64)
    xb = _sine_batch(3, 50, 8, seed=22, dtype=torch.float64)
    st0 = c.init_state(3)
    assert all(float(t.abs().sum()) == 0 for t in st0.tensors().values())
    out_a = c(xa)
    carried = c(xb, state=out_a.state)
    fresh = c(xb)                                  # state=None -> zeros
    alone = c(xb, state=c.init_state(3))
    assert torch.equal(fresh.readout, alone.readout), "fresh run != explicit zero state"
    assert not torch.allclose(carried.readout, fresh.readout, atol=1e-6), \
        "carried state had no effect (state not actually used)"
    # run A then B with reset in between must equal B alone, bit for bit
    c(xa); again = c(xb)
    assert torch.equal(again.readout, fresh.readout), "previous sequence leaked into a fresh run"
    det = out_a.state.detach()
    assert all(not t.requires_grad for t in det.tensors().values())
    return "fresh runs identical; carried state differs (state is real, resets are complete)"


def test_E2_determinism_and_seeds():
    a, b, d = _mk(seed=7), _mk(seed=7), _mk(seed=8)
    for (n1, p1), (n2, p2) in zip(a.named_parameters(), b.named_parameters()):
        assert torch.equal(p1, p2), f"same seed gave different parameter {n1}"
    assert not torch.equal(a.w_in, d.w_in), "different seeds gave identical weights"
    x = _sine_batch(3, 40, 8)
    a.eval(); b.eval()
    assert torch.equal(a(x).readout, b(x).readout), "same seed + input gave different outputs"
    assert torch.equal(a(x).readout, a(x).readout), "repeated run not deterministic"
    return "same seed -> identical params and outputs; different seed -> different params"


# ---- F. numerical stability ---------------------------------------------------------
def test_F1_long_run_stability():
    c = _mk()
    c.eval()
    out = c(_sine_batch(4, 1500, 8, seed=3), return_activity=True)
    rep = validate_output(c, out)
    assert rep.finite and rep.ok, rep.issues
    act = out.activity
    first, last = act.v_e[:, :500].abs().max(), act.v_e[:, -500:].abs().max()
    assert last < 3 * first + 1.0, f"membrane growth: first third {float(first):.2f} -> last {float(last):.2f}"
    assert 0 < rep.mean_rate_e < 0.3 and 0 < rep.mean_rate_i < 0.5, (rep.mean_rate_e, rep.mean_rate_i)
    return (f"T=1500: max|v|={rep.max_abs_v:.2f}, rates E={rep.mean_rate_e:.4f}/I={rep.mean_rate_i:.4f}, "
            f"clamp fraction={rep.clamp_fraction:.4f}")


def test_F2_instability_is_detected_not_hidden():
    c = _mk()
    c.eval()
    x = _sine_batch(2, 64, 8)
    bad = x.clone(); bad[0, 3, 2] = float("nan")
    m1 = _expect_raises(NumericalInstabilityError, lambda: c(bad))
    inf = x.clone(); inf[1, 5, 0] = float("inf")
    _expect_raises(NumericalInstabilityError, lambda: c(inf))
    m2 = _expect_raises(NumericalInstabilityError, lambda: c(x * 1e7))
    assert "exploded" in m2 or "non-finite" in m2
    return f"NaN, Inf and 1e7-amplitude inputs raised NumericalInstabilityError ({m2[:50]}...)"


# ---- homeostasis ----------------------------------------------------------------------
def test_H1_homeostasis_bounded_and_isolated():
    c = _mk()
    c.train()
    x = _sine_batch(8, 100, 8)
    before = {n: p.detach().clone() for n, p in c.named_parameters()}
    for _ in range(5):
        c(x)
    assert int(c.homeostasis.n_observed) == 5
    info = c.homeostasis_step()
    after = {n: p.detach() for n, p in c.named_parameters()}
    assert all(torch.equal(before[n], after[n]) for n in before), "homeostasis modified trainable parameters"
    assert not any(n.startswith("homeostasis") for n, _ in c.named_parameters()), "offsets must be buffers"
    off = c.homeostasis.theta_offset
    assert (off >= c.cfg.threshold_offset_min).all() and (off <= c.cfg.threshold_offset_max).all()
    assert float(off.abs().max()) <= c.cfg.homeostasis_max_step + 1e-9, "step bound violated"
    for _ in range(300):                            # push hard; bounds must hold
        c.homeostasis.observe(torch.full((c.N,), 0.9))
        c.homeostasis_step()
    assert float(c.homeostasis.theta_offset.max()) <= c.cfg.threshold_offset_max + 1e-9
    assert c.homeostasis.saturation_fraction() > 0.9, "expected saturation to be reported under extreme rates"
    return f"first step mean offset={info['mean_offset']:.4f}; bounds held; saturation reported"


def test_H2_homeostasis_direction_and_effect():
    c = _mk()
    c.train()
    x = _sine_batch(16, 100, 8)
    with torch.no_grad():
        c(x)
        high = c.homeostasis.rate_ema > c.homeostasis.target_rate
        low = c.homeostasis.rate_ema < c.homeostasis.target_rate
        old = c.homeostasis.theta_offset.clone()
        c.homeostasis_step()
        d = c.homeostasis.theta_offset - old
    assert (d[high] >= 0).all() and (d[low] <= 0).all(), "threshold moved in the wrong direction"
    c2 = _mk(seed=0)
    c2.train()
    def err():
        with torch.no_grad():
            o = c2(_sine_batch(16, 100, 8, seed=999), track_homeostasis=False)
        r = o.rates.mean(0)
        t = c2.homeostasis.target_rate
        return float((r - t).abs().mean())
    e0 = err()
    for i in range(60):
        with torch.no_grad():
            c2(_sine_batch(16, 100, 8, seed=100 + i))
        c2.homeostasis_step()
    e1 = err()
    return f"directions correct; mean |rate - target| {e0:.4f} -> {e1:.4f} (informational, not a pass criterion)"


# ---- G. learning smoke test -----------------------------------------------------------
def test_G1_learning_smoke():
    torch.manual_seed(0)
    c = _mk(input_dim=3, output_dim=3, n_neurons=96)
    c.train()
    opt = torch.optim.Adam(c.parameters(), lr=3e-3)
    f = torch.tensor([0.03, 0.05, 0.08])

    def batch(B, T, seed):
        g = torch.Generator().manual_seed(seed)
        ph = torch.rand(B, 1, 3, generator=g) * 2 * math.pi
        t = torch.arange(T + 1, dtype=torch.float32).view(1, -1, 1)
        s = torch.sin(2 * math.pi * f.view(1, 1, 3) * t + ph)
        return s[:, :-1], s[:, 1:]            # input_t, target = input_{t+1}

    x_eval, y_eval = batch(32, 80, 12345)
    persistence = float(F.mse_loss(x_eval, y_eval))           # "predict the last input" baseline
    zero_pred = float(F.mse_loss(torch.zeros_like(y_eval), y_eval))
    snap = {n: p.detach().clone() for n, p in c.named_parameters()}
    losses = []
    for it in range(150):
        x, y = batch(16, 80, it)
        opt.zero_grad()
        loss = F.mse_loss(c(x).readout, y)
        loss.backward()
        for n, p in c.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"bad grad {n} at it {it}"
        torch.nn.utils.clip_grad_norm_(c.parameters(), 5.0)
        opt.step()
        c.homeostasis_step()
        losses.append(float(loss))
    c.eval()
    with torch.no_grad():
        held = float(F.mse_loss(c(x_eval).readout, y_eval))
    changed = {n: float((p.detach() - snap[n]).abs().max()) for n, p in c.named_parameters()}
    for n in ("w_in", "w_rec_raw", "readout.weight", "pop_e.tau_mem_raw", "pop_e.tau_adapt_raw"):
        assert changed[n] > 0, f"{n} did not update"
    assert all(math.isfinite(l) for l in losses)
    first, last = sum(losses[:5]) / 5, sum(losses[-5:]) / 5
    assert last < first, f"training loss did not decrease ({first:.4f} -> {last:.4f})"
    return (f"train loss {first:.4f} -> {last:.4f} (mean of first/last 5 steps); held-out phases loss {held:.4f}; "
            f"reference: zero-pred {zero_pred:.4f}, persistence {persistence:.4f}. "
            "Optimizer + gradient path verified only; NOT evidence of generalisation or intelligence.")


# ---- H. device ------------------------------------------------------------------------
def test_H3_cpu_device():
    c = _mk()
    assert next(c.parameters()).device.type == "cpu"
    out = c(_sine_batch(2, 20, 8))
    assert out.readout.device.type == "cpu"
    return "model and outputs on CPU"


def test_H4_cuda_device():
    if not torch.cuda.is_available():
        return "NOT RUN: CUDA not available"
    c = _mk(dtype="float64", seed=3)
    g = _mk(dtype="float64", seed=3).cuda()
    g.load_state_dict(c.state_dict())
    x = _sine_batch(4, 30, 8, dtype=torch.float64)
    oc, og = c(x), g(x.cuda())
    assert og.readout.device.type == "cuda"
    assert torch.allclose(oc.readout, og.readout.cpu(), atol=1e-6), "CPU/CUDA outputs differ"
    og.readout.sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in g.parameters())
    return "CUDA forward matches CPU (float64, atol 1e-6); CUDA backward finite"


def test_I1_integrity_validator():
    c = _mk()
    c.eval()
    rep = validate_output(c, c(_sine_batch(4, 100, 8), return_activity=True))
    assert rep.finite and rep.spikes_binary is True
    silent = validate_output(c, c(torch.zeros(2, 100, 8), return_activity=True))
    assert any("silent" in s for s in silent.issues), "validator failed to flag a silent network"
    return f"normal run issues={rep.issues}; zero-input run flagged: {silent.issues}"


ALL_TESTS = [
    ("A1 construction & shapes", test_A1_construction_and_shapes),
    ("A2 config validation", test_A2_config_validation),
    ("A3 Dale's law, mask, spectral radius", test_A3_dale_law_and_weights),
    ("A4 heterogeneous time constants valid", test_A4_heterogeneous_time_constants),
    ("B1 single/multi-step, batch sizes", test_B1_single_and_multi_step_and_batches),
    ("B2 variable sequence lengths", test_B2_variable_lengths),
    ("C1 ALIF step vs closed form", test_C1_hand_computed_step),
    ("C2 E/I spiking, discrete, adaptation", test_C2_populations_spike_discrete_and_adapt),
    ("C3 refractory behaviour", test_C3_refractory),
    ("C4 surrogate function", test_C4_surrogate_function),
    ("D1 gradients finite & present", test_D1_gradients_finite_and_present),
    ("D2 gradient through time", test_D2_gradient_flows_through_adaptation_and_time),
    ("E1 reset / no leakage", test_E1_reset_and_no_leak),
    ("E2 determinism & seeds", test_E2_determinism_and_seeds),
    ("F1 long-run stability", test_F1_long_run_stability),
    ("F2 instability detection", test_F2_instability_is_detected_not_hidden),
    ("H1 homeostasis bounded & isolated", test_H1_homeostasis_bounded_and_isolated),
    ("H2 homeostasis direction/effect", test_H2_homeostasis_direction_and_effect),
    ("G1 learning smoke test", test_G1_learning_smoke),
    ("H3 CPU device", test_H3_cpu_device),
    ("H4 CUDA device", test_H4_cuda_device),
    ("I1 integrity validator", test_I1_integrity_validator),
]


def run_all_tests() -> bool:
    print(f"torch {torch.__version__} | CUDA available: {torch.cuda.is_available()}\n")
    rows = []
    for name, fn in ALL_TESTS:
        t0 = time.time()
        try:
            detail = fn() or ""
            status = "NOT RUN" if detail.startswith("NOT RUN") else "PASS"
        except Exception as e:                       # noqa: BLE001 - report every failure
            status = "FAIL"
            tb = traceback.extract_tb(e.__traceback__)[-1]
            detail = f"{type(e).__name__}: {e} (line {tb.lineno})"
        rows.append((name, status, time.time() - t0, detail))
        print(f"[{status:7s}] {name:42s} {rows[-1][2]:6.2f}s  {detail}")
    n_pass = sum(r[1] == "PASS" for r in rows)
    n_fail = sum(r[1] == "FAIL" for r in rows)
    n_skip = sum(r[1] == "NOT RUN" for r in rows)
    print(f"\nSUMMARY: {n_pass} passed, {n_fail} failed, {n_skip} not run, of {len(rows)}")
    return n_fail == 0


if __name__ == "__main__":
    run_all_tests()
