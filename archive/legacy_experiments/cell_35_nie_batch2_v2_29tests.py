# ======================================================================================
# GENERATED FILE -- built by build_colab_cell.py. DO NOT EDIT; edit the modular sources and rebuild.
#   nie_core_v1.py  sha256 535fef9a715a6de234ff7413ab047516a4b823dd74b8bf88e5ff3bed26a082b9
#   nie_tasks.py    sha256 8213b4a51dc7dfadad6a4bf954e7129c775da29a83d7dc5c0342f666f7b8cef7
#   nie_batch2.py   sha256 f9d584a253cb40dc28485b617eac47186bba98818aacf99e9dcdbdeb06bf01c7
# ======================================================================================
from __future__ import annotations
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



"""
NIE Batch 2 -- controlled synthetic tasks, leakage-safe splits, baselines and metrics.

NumPy only (no torch), so every function here can be executed and tested without PyTorch.
All tasks are SELF-SUPERVISED NEXT-SYMBOL PREDICTION: the target at position t is the symbol at
position t+1 of the same stream.  A per-position boolean `mask` marks "determinate" positions
(positions whose next symbol is fully determined by earlier context under the generating rule).
The mask is derived from the generator's rule; it never enters the model's input.

Symbol allocation (VOCAB = 16, one-hot):
    0..6   motif task        start {0,3}, middle {1,5}, end {2,4}, filler 6
    7..10  paired-associate cues (and 7 doubles as the recall QUERY symbol)
    11..14 paired-associate values / recall items
    15     BLANK (delay filler and padding)

Tasks
-----
motif   : [start, middle, FILL*lag, end]*K.  end = 2 if start == 0 else 4.  The end is determined by
          the start symbol (lag+1 .. 2 symbols back), NOT by the current symbol -> a last-symbol-only
          predictor is at 50% on determinate positions.  Held-out COMBINATIONS: motif adjacencies
          (0,3),(3,0),(1,2),(2,1) never occur in training sequences; held-out sequences use only them.
pa      : per-episode cue->value mapping shown in a study block, then probed.  Probe-cue positions are
          determinate only given the episode's own study block.  DEFAULT split level is "mapping": the
          set of possible cue->value mappings is partitioned (deterministically, ~25% test, both splits
          non-empty) so HELD-OUT MAPPINGS never occur in training.  The legacy level "sequence" only
          hash-splits whole sequences (held-out SEQUENCES, but mappings are shared between splits).
recall  : [item, BLANK*d, QUERY, item].  Determinate at the QUERY position (delayed recall).
"""

import itertools
import zlib
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

VOCAB = 16
FILL = 6
BLANK = 15
RECALL_QUERY = 7
PA_CUES = (7, 8, 9, 10)
PA_VALUES = (11, 12, 13, 14)
RECALL_ITEMS = (11, 12, 13, 14)
MOTIF_TYPES = [(0, 1), (0, 5), (3, 1), (3, 5)]          # (start symbol, middle symbol)
END_OF = {0: 2, 3: 4}
HELD_OUT_PAIRS = {(0, 3), (3, 0), (1, 2), (2, 1)}        # adjacent motif-type pairs
HELD_OUT_SUCC = {0: 3, 3: 0, 1: 2, 2: 1}
TRAIN_SUCC = {i: [j for j in range(4) if (i, j) not in HELD_OUT_PAIRS] for i in range(4)}


@dataclass
class SeqBatch:
    symbols: np.ndarray            # (B, S) int64, padded with BLANK
    lengths: np.ndarray            # (B,)   int64, number of real symbols
    targets: np.ndarray            # (B, S) int64, next symbol, -1 where undefined
    mask: np.ndarray               # (B, S) bool, determinate evaluation positions
    task: str
    info: Dict[str, list] = field(default_factory=dict)

    @property
    def B(self) -> int:
        return self.symbols.shape[0]

    def row(self, b: int) -> np.ndarray:
        return self.symbols[b, : self.lengths[b]]

    def subset(self, idx: Sequence[int]) -> "SeqBatch":
        idx = np.asarray(idx)
        return SeqBatch(self.symbols[idx], self.lengths[idx], self.targets[idx], self.mask[idx], self.task,
                        {k: [v[i] for i in idx] for k, v in self.info.items()})


def stable_hash(seq: Sequence[int]) -> int:
    return zlib.crc32(bytes(int(s) for s in seq))


def split_of(seq: Sequence[int]) -> str:
    """Deterministic, model-independent split: 20% of the symbol-sequence space is 'test'."""
    return "test" if stable_hash(seq) % 5 == 0 else "train"


def seq_hashes(batch: SeqBatch) -> List[int]:
    return [stable_hash(batch.row(b)) for b in range(batch.B)]


def _finish(seqs: List[List[int]], mask_pos: List[List[int]], task: str, info: Dict[str, list]) -> SeqBatch:
    B = len(seqs)
    S = max(len(s) for s in seqs)
    sym = np.full((B, S), BLANK, dtype=np.int64)
    tgt = np.full((B, S), -1, dtype=np.int64)
    msk = np.zeros((B, S), dtype=bool)
    lens = np.zeros(B, dtype=np.int64)
    for b, s in enumerate(seqs):
        n = len(s)
        sym[b, :n] = s
        tgt[b, : n - 1] = s[1:]
        lens[b] = n
        for p in mask_pos[b]:
            assert 0 <= p < n - 1, "determinate position needs a next symbol"
            msk[b, p] = True
    return SeqBatch(sym, lens, tgt, msk, task, info)


# ---------------------------------------------------------------------------------------
# generators
# ---------------------------------------------------------------------------------------
def _motif_symbols(t: int, lag: int) -> List[int]:
    s, m = MOTIF_TYPES[t]
    return [s, m] + [FILL] * lag + [END_OF[s]]


def gen_motif(rng: np.random.RandomState, B: int, n_motifs: Tuple[int, int] = (2, 4),
              lags: Sequence[int] = (0, 1), heldout: bool = False) -> SeqBatch:
    seqs, masks, types_l, lag_l = [], [], [], []
    for _ in range(B):
        K = int(rng.randint(n_motifs[0], n_motifs[1] + 1))
        assert K >= 2, "K >= 2 so train/test sequences cannot coincide"
        lag = int(lags[rng.randint(len(lags))])
        t = int(rng.randint(4))
        types = [t]
        for _ in range(K - 1):
            t = HELD_OUT_SUCC[t] if heldout else int(TRAIN_SUCC[t][rng.randint(len(TRAIN_SUCC[t]))])
            types.append(t)
        seq, pos = [], []
        for t in types:
            m = _motif_symbols(t, lag)
            pos.append(len(seq) + len(m) - 2)          # symbol before the end symbol
            seq.extend(m)
        seqs.append(seq); masks.append(pos); types_l.append(types); lag_l.append(lag)
    return _finish(seqs, masks, "motif", {"types": types_l, "lag": lag_l})


# ---- paired-associate mapping-level split ------------------------------------------------
_SPLIT_CACHE: Dict[int, Dict[tuple, str]] = {}


def _all_mappings(n: int) -> List[tuple]:
    cues = PA_CUES[:n]
    return [tuple(zip(cues, vals)) for vals in itertools.permutations(PA_VALUES, n)]


def _split_table(n: int) -> Dict[tuple, str]:
    """Deterministic partition of all cue->value mappings for n pairs: the 25% with the smallest crc32
    are 'test' (at least one), the rest 'train'.  Both splits are non-empty for every n in 1..4."""
    if n not in _SPLIT_CACHE:
        ranked = sorted(_all_mappings(n), key=lambda m: (zlib.crc32(bytes(int(x) for p in m for x in p)), m))
        n_test = max(1, int(round(0.25 * len(ranked))))
        _SPLIT_CACHE[n] = {m: ("test" if i < n_test else "train") for i, m in enumerate(ranked)}
    return _SPLIT_CACHE[n]


def pa_mapping_key(mapping) -> tuple:
    items = mapping.items() if isinstance(mapping, dict) else mapping
    return tuple(sorted((int(c), int(v)) for c, v in items))


def mapping_split(mapping) -> str:
    key = pa_mapping_key(mapping)
    return _split_table(len(key))[key]


def assert_pa_disjoint(train: "SeqBatch", test: "SeqBatch") -> None:
    """Explicit proof obligations for a mapping-level split (raises AssertionError on any violation):
    (1) the sets of cue->value mappings in the two batches are disjoint, (2) every mapping carries the
    correct split label, (3) the whole sequences are disjoint as well."""
    ktr = {pa_mapping_key(m) for m in train.info["mapping"]}
    kte = {pa_mapping_key(m) for m in test.info["mapping"]}
    if not ktr or not kte:
        raise AssertionError("empty split")
    shared = ktr & kte
    if shared:
        raise AssertionError(f"{len(shared)} cue->value mapping(s) occur in BOTH train and test")
    bad_tr = [k for k in ktr if mapping_split(k) != "train"]
    bad_te = [k for k in kte if mapping_split(k) != "test"]
    if bad_tr or bad_te:
        raise AssertionError(f"mapping(s) on the wrong side of the split: train {len(bad_tr)}, test {len(bad_te)}")
    if set(seq_hashes(train)) & set(seq_hashes(test)):
        raise AssertionError("train/test sequences overlap")


def gen_pa(rng: np.random.RandomState, B: int, n_pairs: int = 3, split: str = "train",
           level: str = "mapping") -> SeqBatch:
    """level='mapping' (default): held-out MAPPINGS.  level='sequence': held-out SEQUENCES only
    (mappings are shared between splits) -- kept for comparison, not used by the experiments."""
    assert 1 <= n_pairs <= 4 and split in ("train", "test") and level in ("mapping", "sequence")
    pool = [m for m, sp in _split_table(n_pairs).items() if sp == split]
    if not pool:
        raise ValueError(f"no mappings in split '{split}' for n_pairs={n_pairs}")
    seqs, masks, maps = [], [], []
    while len(seqs) < B:
        cues = list(PA_CUES[:n_pairs])
        if level == "mapping":
            mapping = {int(c): int(v) for c, v in pool[rng.randint(len(pool))]}
        else:
            vals = rng.permutation(PA_VALUES)[:n_pairs]
            mapping = {int(c): int(v) for c, v in zip(cues, vals)}
        study = [int(c) for c in rng.permutation(cues)]
        probe = [int(c) for c in rng.permutation(cues)]
        seq = []
        for c in study:
            seq += [c, mapping[c]]
        probe_start = len(seq)
        for c in probe:
            seq += [c, mapping[c]]
        if level == "sequence" and split_of(seq) != split:
            continue                                     # reject: wrong side of the hash split
        seqs.append(seq)
        masks.append([probe_start + 2 * k for k in range(n_pairs)])
        maps.append(mapping)
    return _finish(seqs, masks, "pa", {"mapping": maps, "split": [split] * B, "level": [level] * B})


def gen_recall(rng: np.random.RandomState, B: int, delays: Sequence[int] = (1, 2, 3)) -> SeqBatch:
    seqs, masks, dl = [], [], []
    for _ in range(B):
        d = int(delays[rng.randint(len(delays))])
        x = int(RECALL_ITEMS[rng.randint(len(RECALL_ITEMS))])
        seqs.append([x] + [BLANK] * d + [RECALL_QUERY, x])
        masks.append([d + 1])                              # QUERY position; target = x
        dl.append(d)
    return _finish(seqs, masks, "recall", {"delay": dl})


# ---------------------------------------------------------------------------------------
# baselines and metrics (all evaluated on the batch's own determinate positions)
# ---------------------------------------------------------------------------------------
def masked_pairs(batch: SeqBatch) -> Tuple[np.ndarray, np.ndarray]:
    """(current symbol, target symbol) at determinate positions."""
    cur = batch.symbols[batch.mask]
    tgt = batch.targets[batch.mask]
    return cur, tgt


def persistence_accuracy(batch: SeqBatch) -> float:
    cur, tgt = masked_pairs(batch)
    return float((cur == tgt).mean())


def uniform_baseline(vocab: int = VOCAB) -> Dict[str, float]:
    return {"accuracy": 1.0 / vocab, "nll": float(np.log(vocab))}


def ngram1_baseline(train: SeqBatch, test: SeqBatch, vocab: int = VOCAB) -> Dict[str, float]:
    """Best predictor that sees ONLY the current symbol (fit on train determinate positions,
    add-one smoothing).  A model must beat this to claim it used context beyond the last symbol."""
    cur, tgt = masked_pairs(train)
    counts = np.ones((vocab, vocab))
    for c, t in zip(cur, tgt):
        counts[c, t] += 1
    probs = counts / counts.sum(1, keepdims=True)
    tc, tt = masked_pairs(test)
    pred = probs[tc].argmax(1)
    return {"accuracy": float((pred == tt).mean()),
            "nll": float(-np.log(probs[tc, tt]).mean())}


def accuracy_metrics(pred: np.ndarray, target: np.ndarray, vocab: int = VOCAB) -> Dict[str, float]:
    """Accuracy and balanced accuracy (mean per-class recall over classes present in `target`)."""
    pred, target = np.asarray(pred), np.asarray(target)
    if target.size == 0:
        return {"acc": float("nan"), "bal_acc": float("nan"), "n": 0}
    acc = float((pred == target).mean())
    recalls = [float((pred[target == c] == c).mean()) for c in np.unique(target)]
    return {"acc": acc, "bal_acc": float(np.mean(recalls)), "n": int(target.size)}


# ---------------------------------------------------------------------------------------
# self tests (pure NumPy; run with `python nie_tasks.py`)
# ---------------------------------------------------------------------------------------
def _types_adjacent(types: List[int]) -> List[Tuple[int, int]]:
    return list(zip(types[:-1], types[1:]))


def run_task_tests() -> bool:
    results = []

    def check(name, fn):
        try:
            detail = fn() or ""
            results.append((name, "PASS", detail))
        except Exception as e:                                   # noqa: BLE001
            results.append((name, "FAIL", f"{type(e).__name__}: {e}"))

    def t_determinism():
        a = gen_motif(np.random.RandomState(3), 20)
        b = gen_motif(np.random.RandomState(3), 20)
        assert (a.symbols == b.symbols).all() and (a.mask == b.mask).all()
        c = gen_motif(np.random.RandomState(4), 20)
        assert not (a.symbols.shape == c.symbols.shape and (a.symbols == c.symbols).all())
        return "same seed -> identical batch"

    def t_targets_are_next_symbol():
        for gen in (lambda r: gen_motif(r, 30), lambda r: gen_pa(r, 30), lambda r: gen_recall(r, 30)):
            bt = gen(np.random.RandomState(1))
            for b in range(bt.B):
                n = bt.lengths[b]
                assert (bt.targets[b, : n - 1] == bt.symbols[b, 1:n]).all()
                assert bt.targets[b, n - 1] == -1
                assert not bt.mask[b, n - 1:].any(), "mask beyond last valid transition"
        return "target[t] == symbol[t+1] for all tasks; no mask on the final symbol"

    def t_motif_rule_and_baselines():
        rng = np.random.RandomState(0)
        tr = gen_motif(rng, 600, lags=(0, 1))
        te = gen_motif(np.random.RandomState(1), 600, lags=(0, 1, 2, 3), heldout=True)
        for bt in (tr, te):
            for b in range(bt.B):
                for p in np.where(bt.mask[b])[0]:
                    start = bt.symbols[b, p - 1 - bt.info["lag"][b]] if False else None
                    # walk back to the motif start: it is the symbol 'lag+1' positions before the end
                    lag = bt.info["lag"][b]
                    s0 = bt.symbols[b, p - (1 + lag)]
                    assert s0 in (0, 3)
                    assert bt.targets[b, p] == END_OF[int(s0)], "rule violated"
        # held-out structure
        for types in tr.info["types"]:
            assert not (set(_types_adjacent(types)) & HELD_OUT_PAIRS), "held-out pair leaked into train"
        for types in te.info["types"]:
            assert all(p in HELD_OUT_PAIRS for p in _types_adjacent(types)), "test uses a non-held-out pair"
            assert len(types) >= 2
        tr_h, te_h = set(seq_hashes(tr)), set(seq_hashes(te))
        assert not (tr_h & te_h), "train/test sequence overlap"
        g1 = ngram1_baseline(tr, te)
        pers = persistence_accuracy(te)
        assert 0.4 <= g1["accuracy"] <= 0.6, g1
        assert pers < 0.05
        return f"1-gram optimum acc={g1['accuracy']:.3f}, persistence={pers:.3f}, 0 overlapping sequences"

    def t_pa():
        counts = []
        for n in (1, 2, 3, 4):
            tab = _split_table(n)
            n_te = sum(v == "test" for v in tab.values()); n_tr = len(tab) - n_te
            assert n_tr > 0 and n_te > 0, f"n_pairs={n}: empty split"
            counts.append(f"n={n}: {n_tr}/{n_te}")
        trn = gen_pa(np.random.RandomState(0), 400, 3, "train")
        tst = gen_pa(np.random.RandomState(1), 400, 3, "test")
        assert trn.info["level"][0] == "mapping" and tst.info["split"][0] == "test"
        assert_pa_disjoint(trn, tst)                       # mappings AND sequences disjoint
        ktr = {pa_mapping_key(m) for m in trn.info["mapping"]}
        kte = {pa_mapping_key(m) for m in tst.info["mapping"]}
        assert len(ktr) == len(_split_table(3)) - 6 and len(kte) == 6, (len(ktr), len(kte))
        try:                                               # negative control: two TRAIN batches must fail
            assert_pa_disjoint(trn, gen_pa(np.random.RandomState(5), 400, 3, "train"))
        except AssertionError:
            pass
        else:
            raise RuntimeError("assert_pa_disjoint failed to detect overlapping mappings")
        for bt in (trn, tst):
            for b in range(bt.B):
                mp = bt.info["mapping"][b]
                row = bt.row(b)
                n = 3
                for p in np.where(bt.mask[b])[0]:
                    assert p >= 2 * n, "determinate position must be in the probe block"
                    assert bt.targets[b, p] == mp[int(row[p])]
                    study = {int(row[2 * k]): int(row[2 * k + 1]) for k in range(n)}
                    assert study[int(row[p])] == bt.targets[b, p], "answer not recoverable from the study block"
        g1 = ngram1_baseline(trn, tst)
        assert g1["accuracy"] < 0.5, f"1-gram baseline too high: {g1}"
        return (f"mapping-level split (train/test mappings per n: {', '.join(counts)}); n=3 uses "
                f"{len(ktr)} train / {len(kte)} test mappings, 0 shared; 1-gram optimum acc={g1['accuracy']:.3f}")

    def t_pa_sequence_level():
        trn = gen_pa(np.random.RandomState(0), 400, 3, "train", level="sequence")
        tst = gen_pa(np.random.RandomState(1), 400, 3, "test", level="sequence")
        assert not (set(seq_hashes(trn)) & set(seq_hashes(tst))), "sequence-level split overlap"
        assert all(split_of(trn.row(b)) == "train" for b in range(trn.B))
        assert all(split_of(tst.row(b)) == "test" for b in range(tst.B))
        shared = {pa_mapping_key(m) for m in trn.info["mapping"]} & {pa_mapping_key(m) for m in tst.info["mapping"]}
        assert shared, "legacy sequence-level split is expected to share mappings (that is the difference)"
        try:
            assert_pa_disjoint(trn, tst)
        except AssertionError:
            pass
        else:
            raise RuntimeError("mapping-disjointness check should reject a sequence-level split")
        return f"sequence-level split: sequences disjoint but {len(shared)} mapping(s) shared (as expected)"

    def t_recall():
        bt = gen_recall(np.random.RandomState(0), 200, delays=(1, 2, 5))
        for b in range(bt.B):
            row = bt.row(b)
            d = bt.info["delay"][b]
            assert row[0] == row[-1] and row[d + 1] == RECALL_QUERY
            assert bt.mask[b].sum() == 1 and bt.mask[b, d + 1] and bt.targets[b, d + 1] == row[0]
            assert (row[1: d + 1] == BLANK).all()
        g1 = ngram1_baseline(bt, bt)
        assert g1["accuracy"] < 0.4
        return f"1-gram optimum acc={g1['accuracy']:.3f} (chance 0.25)"

    def t_metrics():
        m = accuracy_metrics(np.array([1, 1, 2, 3]), np.array([1, 1, 1, 3]))
        assert abs(m["acc"] - 0.75) < 1e-9 and abs(m["bal_acc"] - (2 / 3 + 1) / 2) < 1e-9
        return "accuracy / balanced accuracy correct on a hand example"

    for name, fn in (("determinism", t_determinism), ("targets are next symbols", t_targets_are_next_symbol),
                     ("motif rule, held-out combos, baselines", t_motif_rule_and_baselines),
                     ("paired-associate mapping-level split", t_pa),
                     ("paired-associate sequence-level split (legacy)", t_pa_sequence_level), ("recall task", t_recall),
                     ("metrics", t_metrics)):
        check(name, fn)
    for name, status, detail in results:
        print(f"[{status}] {name:42s} {detail}")
    return all(s == "PASS" for _, s, _ in results)



# ======================= glue for the single-file build =======================
import types as _types
T = _types.SimpleNamespace(**dict(globals()))          # exposes nie_tasks names as T.<name>
_core_module = _types.SimpleNamespace(ALL_TESTS=ALL_TESTS)
# =============================================================================
"""
NIE Batch 2 -- Integrated Learning & Memory, built ON TOP of the unchanged Core v1.

Requires: nie_core_v1.py and nie_tasks.py (same folder), or the generated single-cell file.

Architecture (see also the architecture document)
-------------------------------------------------
Pathway separation (nothing below shares an update rule with anything else):
  SLOW weights       core.w_in, core.bias, core.w_rec_raw, core time constants, head, WM weights,
                     fast.raw_eta (the *plasticity coefficient*): trained ONLY by surrogate-gradient BPTT.
  FAST plasticity    FastState.delta (B,N,N) -- per-episode, non-parameter, updated ONLY by the Hebbian
                     eligibility-trace rule inside forward; decays; reset at episode start.
  WORKING memory     GatedWorkingMemory state (B,K) -- gated, driven by spike traces; temporary.
  EPISODIC memory    EpisodicStore -- persistent, capacity-limited key/value store written from neural
                     window summaries (detached); the only persistent memory besides slow weights.
  REPLAY             ReplayBuffer of observed input streams; Consolidator mixes replayed streams into the
                     SAME BPTT objective (no second learning rule on slow weights).

Per-timestep data flow (forward):
  one-hot symbol input -> input current + slow recurrent current [+ fast Dale-safe delta current]
  -> ALIF E/I populations (Core v1 `ALIFPopulation.step`) -> spike trace
  -> fast plasticity update | working-memory update
  -> at each window end: window summary -> episodic READ (query) -> episodic WRITE (prev -> current)
  -> prediction head on [spike trace, adaptation, WM state, retrieved value] -> next-symbol logits.

Which parts run when:
  inference : everything above, no optimizer, store/fast state evolve.
  training  : same + loss + BPTT (+ homeostasis_step after the optimizer).
  memory writing : only episodic write (flag `epi_write`) and the fast Hebbian update (flag `fast`).
  replay    : training with batches drawn from the ReplayBuffer, same forward path.

Dale's law with fast plasticity:  W_eff[i,j] = sign_j * relu(M_ij + delta_ij) * mask_ij,
M = softplus(w_rec_raw) capped.  The sign comes only from the presynaptic neuron, so no fast update can flip it.
"""

import math
import time
import traceback
from dataclasses import dataclass, field, fields
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F



class Batch2ConfigError(ValueError):
    pass


# ----------------------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------------------
@dataclass
class Batch2Config:
    core: NIEConfig
    steps_per_symbol: int = 6
    vocab: int = VOCAB
    # fast plasticity (non-gradient state; eta is a slow, BPTT-trained coefficient)
    fast_decay: float = 0.98            # per-step decay of delta
    fast_elig_decay: float = 0.6        # per-step decay of the presynaptic eligibility trace
    fast_eta_init: float = 0.05
    fast_bound: float = 3.0             # |delta| <= fast_bound * mean initial recurrent magnitude
    # working memory
    wm_units: int = 16
    wm_gate_bias: float = -2.0          # sigmoid(-2) ~ 0.12: retain by default
    # episodic memory
    epi_capacity: int = 64
    epi_topk: int = 1
    epi_temperature: float = 0.05
    epi_min_score: float = 0.0
    # head
    head_use_adaptation: bool = True

    def validate(self) -> None:
        def req(c, m):
            if not c:
                raise Batch2ConfigError(m)
        self.core.validate()
        req(self.core.readout_from == "E",
            "Batch2Config requires core.readout_from == 'E': the system's spike trace is built from excitatory "
            f"spikes only (got readout_from={self.core.readout_from!r})")
        req(self.steps_per_symbol >= 1, "steps_per_symbol >= 1")
        req(self.core.input_dim == self.vocab, "core.input_dim must equal vocab (one-hot input)")
        req(0.0 < self.fast_decay < 1.0 and 0.0 <= self.fast_elig_decay < 1.0, "fast decays must be in (0,1)")
        req(self.fast_eta_init > 0 and self.fast_bound > 0, "fast_eta_init and fast_bound must be > 0")
        req(self.wm_units >= 1, "wm_units >= 1")
        req(self.epi_capacity >= 1 and self.epi_topk >= 1 and self.epi_topk <= self.epi_capacity,
            "episodic capacity/topk invalid")
        req(self.epi_temperature > 0, "epi_temperature > 0")


@dataclass
class Flags:
    """Runtime switches (not architecture): which mechanisms are active in this forward pass."""
    fast: bool = True
    wm: bool = True
    epi_read: bool = True
    epi_write: bool = True


def _inv_softplus(y: float) -> float:
    return math.log(math.expm1(y))


# ----------------------------------------------------------------------------------------
# Fast plasticity
# ----------------------------------------------------------------------------------------
@dataclass
class FastState:
    delta: torch.Tensor    # (B, N, N) signed magnitude modulation, zero off the connectivity mask
    elig: torch.Tensor     # (B, N)   presynaptic eligibility trace

    def detach(self) -> "FastState":
        return FastState(self.delta.detach(), self.elig.detach())


class FastPlasticity(nn.Module):
    """Causal (pre-before-post) Hebbian rule with presynaptic eligibility trace, optional third-factor
    modulation, exponential decay and a hard bound.  Update (per step, per batch element):
        elig_t  = lam_e * elig_{t-1} + z_{t-1}
        delta_t = clamp(lam_f * delta_{t-1} + eta_pre * m_t * (z_t outer elig_t) * mask, -bound, +bound)
    The only learnable quantity here is eta (E-pre, I-pre), a slow BPTT-trained coefficient."""

    def __init__(self, core: NIECore, cfg: Batch2Config):
        super().__init__()
        self.N, self.NE, self.NI = core.N, core.NE, core.NI
        with torch.no_grad():
            mag = F.softplus(core.w_rec_raw).clamp(max=core.w_cap)
            self.w_ref = float(mag[core.rec_mask > 0].mean())
        self.bound = cfg.fast_bound * self.w_ref
        self.lam_f, self.lam_e = cfg.fast_decay, cfg.fast_elig_decay
        self.raw_eta = nn.Parameter(torch.full((2,), _inv_softplus(cfg.fast_eta_init)))

    def eta_vector(self) -> torch.Tensor:
        e = F.softplus(self.raw_eta)
        return torch.cat([e[0].expand(self.NE), e[1].expand(self.NI)])

    def init_state(self, B: int, device, dtype) -> FastState:
        return FastState(torch.zeros(B, self.N, self.N, device=device, dtype=dtype),
                         torch.zeros(B, self.N, device=device, dtype=dtype))

    @staticmethod
    def effective_delta_weight(M: torch.Tensor, S: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
        """Signed change of the recurrent matrix caused by `delta`; Dale-safe (sign S fixed, magnitude >= 0)."""
        Mb = M.unsqueeze(0)
        return (torch.relu(Mb + delta) - Mb) * S.unsqueeze(0)

    def update(self, st: FastState, z_post: torch.Tensor, z_pre_prev: torch.Tensor,
               mod: torch.Tensor, mask: torch.Tensor) -> FastState:
        elig = self.lam_e * st.elig + z_pre_prev
        hebb = z_post.unsqueeze(2) * (elig * self.eta_vector()).unsqueeze(1)          # (B, post, pre)
        hebb = hebb * mod.view(-1, 1, 1) * mask.unsqueeze(0)
        delta = (self.lam_f * st.delta + hebb).clamp(-self.bound, self.bound)
        return FastState(delta, elig)


# ----------------------------------------------------------------------------------------
# Working memory
# ----------------------------------------------------------------------------------------
class GatedWorkingMemory(nn.Module):
    """Gated leaky memory units written from NEURAL ACTIVITY (spike trace), never from raw input.
        g_t = sigmoid(Wg f_t + bg);  c_t = tanh(Wc f_t + bc);  m_t = (1-g_t) m_{t-1} + g_t c_t
    With the gate closed (g ~ 0) the state is retained; with it open it is overwritten.
    NOTE: this is a continuous-valued supporting module, not a spiking one (documented limitation)."""

    def __init__(self, n_in: int, n_units: int, gate_bias: float):
        super().__init__()
        self.n_units = n_units
        self.gate = nn.Linear(n_in, n_units)
        self.cand = nn.Linear(n_in, n_units)
        with torch.no_grad():
            self.gate.bias.fill_(gate_bias)

    def init_state(self, B: int, device, dtype) -> torch.Tensor:
        return torch.zeros(B, self.n_units, device=device, dtype=dtype)

    def step(self, feat: torch.Tensor, m: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        g = torch.sigmoid(self.gate(feat))
        c = torch.tanh(self.cand(feat))
        return (1.0 - g) * m + g * c, g


# ----------------------------------------------------------------------------------------
# Episodic memory
# ----------------------------------------------------------------------------------------
@dataclass
class EpisodicStore:
    keys: torch.Tensor     # (B, M, Dk) detached
    values: torch.Tensor   # (B, M, Dv) detached
    valid: torch.Tensor    # (B, M) bool
    age: torch.Tensor      # (B, M) long: global write counter of the entry (-1 if empty)
    meta: torch.Tensor     # (B, M) long: EVALUATION-ONLY ids (-1 if none); never read by the model
    ptr: torch.Tensor      # (B,) long: number of writes so far (ring position = ptr % M)

    def clone(self) -> "EpisodicStore":
        return EpisodicStore(*(t.clone() for t in (self.keys, self.values, self.valid, self.age, self.meta, self.ptr)))


@dataclass
class EpisodicRead:
    retrieved: torch.Tensor   # (B, Dv) zeros where not valid
    score: torch.Tensor       # (B,) best cosine similarity (0 where store empty)
    index: torch.Tensor       # (B,) slot of the best match (-1 where none)
    valid: torch.Tensor       # (B,) bool


class EpisodicMemory(nn.Module):
    """Capacity-limited (FIFO ring) key/value store with cosine-similarity retrieval.
    Parameter-free; the store is passed explicitly so persistence/reset are visible to the caller.
    Writes are functional (new tensors), keys/values are detached: no graph is stored."""

    def __init__(self, key_dim: int, value_dim: int, capacity: int, topk: int = 1,
                 temperature: float = 0.05, min_score: float = 0.0):
        super().__init__()
        self.key_dim, self.value_dim, self.capacity = key_dim, value_dim, capacity
        self.topk, self.temperature, self.min_score = topk, temperature, min_score

    def init_store(self, B: int, device, dtype) -> EpisodicStore:
        M = self.capacity
        return EpisodicStore(torch.zeros(B, M, self.key_dim, device=device, dtype=dtype),
                             torch.zeros(B, M, self.value_dim, device=device, dtype=dtype),
                             torch.zeros(B, M, dtype=torch.bool, device=device),
                             torch.full((B, M), -1, dtype=torch.long, device=device),
                             torch.full((B, M), -1, dtype=torch.long, device=device),
                             torch.zeros(B, dtype=torch.long, device=device))

    def write(self, st: EpisodicStore, key: torch.Tensor, value: torch.Tensor,
              write_mask: Optional[torch.Tensor] = None, meta: Optional[torch.Tensor] = None) -> EpisodicStore:
        B, M = st.valid.shape
        wm = torch.ones(B, dtype=torch.bool, device=key.device) if write_mask is None else write_mask.to(torch.bool)
        slot = st.ptr % M
        sel = F.one_hot(slot, M).to(torch.bool) & wm.unsqueeze(1)                    # (B, M)
        keys = torch.where(sel.unsqueeze(2), key.detach().unsqueeze(1), st.keys)
        vals = torch.where(sel.unsqueeze(2), value.detach().unsqueeze(1), st.values)
        valid = st.valid | sel
        age = torch.where(sel, st.ptr.unsqueeze(1).expand(B, M), st.age)
        md = torch.full((B,), -1, dtype=torch.long, device=key.device) if meta is None else meta.to(torch.long)
        meta_new = torch.where(sel, md.unsqueeze(1).expand(B, M), st.meta)
        return EpisodicStore(keys, vals, valid, age, meta_new, st.ptr + wm.to(torch.long))

    def read(self, st: EpisodicStore, query: torch.Tensor) -> EpisodicRead:
        q = F.normalize(query.detach(), dim=1, eps=1e-8)
        k = F.normalize(st.keys, dim=2, eps=1e-8)
        scores = torch.einsum("bd,bmd->bm", q, k)
        masked = scores.masked_fill(~st.valid, -1e4)
        any_valid = st.valid.any(dim=1)
        kk = min(self.topk, self.capacity)
        top_s, top_i = masked.topk(kk, dim=1)
        if kk == 1:
            w = torch.ones_like(top_s)
        else:
            w = torch.softmax(top_s / self.temperature, dim=1)
        vals = torch.gather(st.values, 1, top_i.unsqueeze(2).expand(-1, -1, self.value_dim))
        retrieved = (w.unsqueeze(2) * vals).sum(dim=1)
        best = top_s[:, 0]
        ok = any_valid & (best >= self.min_score)
        retrieved = retrieved * ok.unsqueeze(1).to(retrieved.dtype)
        return EpisodicRead(retrieved, torch.where(any_valid, best, torch.zeros_like(best)),
                            torch.where(ok, top_i[:, 0], torch.full_like(top_i[:, 0], -1)), ok)

    @staticmethod
    def inspect(st: EpisodicStore, b: int = 0) -> Dict[str, object]:
        v = st.valid[b]
        return {"n_valid": int(v.sum()), "writes": int(st.ptr[b]),
                "ages": st.age[b][v].tolist(), "meta": st.meta[b][v].tolist(),
                "key_norms": st.keys[b][v].norm(dim=1).tolist()}


# ----------------------------------------------------------------------------------------
# System state / outputs
# ----------------------------------------------------------------------------------------
@dataclass
class SystemState:
    """Temporary state: core, fast, wm, window bookkeeping.  Persistent state: `epi` (and slow weights)."""
    core: NIEState
    fast: FastState
    wm: torch.Tensor
    epi: EpisodicStore
    prev_summary: torch.Tensor      # (B, NE) summary of the previous window
    has_prev: torch.Tensor          # (B,) bool

    def detach(self) -> "SystemState":
        return SystemState(self.core.detach(), self.fast.detach(), self.wm.detach(), self.epi,
                           self.prev_summary.detach(), self.has_prev)


@dataclass
class SystemOutput:
    logits: torch.Tensor                  # (B, S, V) at window-end decision steps; zeros for padded windows
    state: SystemState
    window_rates: torch.Tensor            # (B, S, NE) mean E spike rate per window (the neural summary)
    epi_score: torch.Tensor               # (B, S)
    epi_valid: torch.Tensor               # (B, S) bool
    epi_index: torch.Tensor               # (B, S) long
    wm_gate: torch.Tensor                 # (B, S) mean gate at decision steps
    core_rates: torch.Tensor              # (B, N)
    stats: Dict[str, float]
    spikes_e: Optional[torch.Tensor] = None
    spikes_i: Optional[torch.Tensor] = None


# ----------------------------------------------------------------------------------------
# Integrated system
# ----------------------------------------------------------------------------------------
class NIESystem(nn.Module):
    def __init__(self, cfg: Batch2Config):
        super().__init__()
        cfg.validate()
        self.cfg = cfg
        self.core = NIECore(cfg.core)
        for p in self.core.readout.parameters():       # Core v1 readout is unused here (head replaces it)
            p.requires_grad_(False)
        NE = self.core.NE
        self.fast = FastPlasticity(self.core, cfg)
        self.wm = GatedWorkingMemory(NE, cfg.wm_units, cfg.wm_gate_bias)
        self.epi = EpisodicMemory(NE, NE, cfg.epi_capacity, cfg.epi_topk, cfg.epi_temperature, cfg.epi_min_score)
        self.head_in = NE + (NE if cfg.head_use_adaptation else 0) + cfg.wm_units + NE
        self.head = nn.Linear(self.head_in, cfg.vocab)
        with torch.no_grad():
            self.head.weight.mul_(0.5)
            self.head.bias.zero_()
        self.to(dtype=getattr(torch, cfg.core.dtype))

    # ---- state ----
    def new_state(self, B: int, device=None) -> SystemState:
        device = device if device is not None else self.core.w_in.device
        dtype = self.core.w_in.dtype
        NE = self.core.NE
        return SystemState(self.core.init_state(B, device=device, dtype=dtype),
                           self.fast.init_state(B, device, dtype),
                           self.wm.init_state(B, device, dtype),
                           self.epi.init_store(B, device, dtype),
                           torch.zeros(B, NE, device=device, dtype=dtype),
                           torch.zeros(B, dtype=torch.bool, device=device))

    def reset_episode(self, st: SystemState, keep_episodic: bool = True) -> SystemState:
        """Fresh temporary state (core, fast, WM, window bookkeeping).  Episodic store kept unless asked."""
        B = st.wm.shape[0]
        new = self.new_state(B, st.wm.device)
        if keep_episodic:
            new.epi = st.epi
        return new

    def parameter_groups(self) -> Dict[str, List[nn.Parameter]]:
        g = {k: list(v) for k, v in self.core.parameter_groups().items() if k != "readout"}
        g["fast_meta"] = [self.fast.raw_eta]
        g["wm"] = list(self.wm.parameters())
        g["head"] = list(self.head.parameters())
        return g

    def default_flags(self) -> Flags:
        return Flags()

    def homeostasis_step(self):
        return self.core.homeostasis_step()

    # ---- forward ----
    def forward(self, x: torch.Tensor, lengths: Optional[torch.Tensor] = None,
                state: Optional[SystemState] = None, flags: Optional[Flags] = None,
                modulation: Optional[torch.Tensor] = None,
                write_mask: Optional[torch.Tensor] = None, meta_ids: Optional[torch.Tensor] = None,
                collect_spikes: bool = False, track_homeostasis: Optional[bool] = None) -> SystemOutput:
        cfg, core = self.cfg, self.core
        flags = flags if flags is not None else Flags()
        sps = cfg.steps_per_symbol
        if x.dim() != 3 or x.shape[2] != cfg.vocab:
            raise ValueError(f"x must be (B, T, {cfg.vocab}), got {tuple(x.shape)}")
        B, Tn, _ = x.shape
        if Tn % sps != 0:
            raise ValueError(f"T={Tn} must be a multiple of steps_per_symbol={sps}")
        S = Tn // sps
        dtype = core.w_in.dtype
        if x.device != core.w_in.device:
            raise ValueError("x device differs from model device")
        x = x.to(dtype)
        if core.cfg.check_input_finite and not bool(torch.isfinite(x).all()):
            raise NumericalInstabilityError("NIESystem: input contains NaN or Inf (not modified or masked)")
        if lengths is not None:
            lengths = lengths.to(device=x.device, dtype=torch.long)
            if lengths.shape != (B,) or int(lengths.min()) < 0 or int(lengths.max()) > Tn:
                raise ValueError("lengths must be (B,) steps with 0 <= length <= T")
            if bool((lengths % sps != 0).any()):
                raise ValueError("lengths (in steps) must be multiples of steps_per_symbol")
            valid_bt = torch.arange(Tn, device=x.device).unsqueeze(0) < lengths.unsqueeze(1)
        else:
            valid_bt = None
        if modulation is not None and modulation.shape != (B, Tn):
            raise ValueError("modulation must have shape (B, T)")
        if write_mask is not None and write_mask.shape != (B, S):
            raise ValueError("write_mask must have shape (B, S) (one flag per window)")
        if meta_ids is not None and tuple(meta_ids.shape) not in ((B,), (B, S)):
            raise ValueError("meta_ids must have shape (B,) or (B, S): EVALUATION-ONLY ids, never read by the model")
        if state is None:
            state = self.new_state(B, x.device)
        NE, NI, N = core.NE, core.NI, core.N

        M = F.softplus(core.w_rec_raw).clamp(max=core.w_cap)
        Smat = core.rec_mask * core.rec_sign.unsqueeze(0)
        W = M * Smat
        alpha_e, rho_e = core.pop_e.decay_factors()
        alpha_i, rho_i = core.pop_i.decay_factors()
        offset = core.homeostasis.theta_offset.detach().clone()
        off_e, off_i = offset[:NE], offset[NE:]
        i_in = F.linear(x, core.w_in, core.bias)

        cs = state.core
        ve, vi, ae, ai, re, ri, ze, zi, tr = cs.v_e, cs.v_i, cs.a_e, cs.a_i, cs.r_e, cs.r_i, cs.z_e, cs.z_i, cs.trace
        z_all = torch.cat([ze, zi], dim=1)
        fast_st, m_wm, store = state.fast, state.wm, state.epi
        prev_sum, has_prev = state.prev_summary, state.has_prev

        spk_e = torch.zeros(B, NE, device=x.device, dtype=dtype)
        spk_i = torch.zeros(B, NI, device=x.device, dtype=dtype)
        win_spk = torch.zeros(B, NE, device=x.device, dtype=dtype)
        max_abs_v = torch.zeros((), device=x.device, dtype=dtype)
        n_clamped = torch.zeros((), device=x.device, dtype=dtype)
        logits_l, rates_l, sc_l, val_l, idx_l, gate_l = [], [], [], [], [], []
        sp_e_l, sp_i_l = [], []
        ones_b = torch.ones(B, device=x.device, dtype=dtype)
        wm_gate_last = torch.zeros(B, device=x.device, dtype=dtype)

        for t in range(Tn):
            cur = i_in[:, t] + F.linear(z_all, W)
            if flags.fast:
                dW = self.fast.effective_delta_weight(M, Smat, fast_st.delta)
                cur = cur + torch.bmm(dW, z_all.unsqueeze(2)).squeeze(2)
            z_e, ve_n, ae_n, re_n, _th_e, _vp_e, vr_e = core.pop_e.step(cur[:, :NE], ve, ae, re, ze, alpha_e, rho_e, off_e)
            z_i, vi_n, ai_n, ri_n, _th_i, _vp_i, vr_i = core.pop_i.step(cur[:, NE:], vi, ai, ri, zi, alpha_i, rho_i, off_i)
            tr_n = core.readout_kappa * tr + z_e                                  # E spikes are the trace source
            abs_e, abs_i = vr_e.abs(), vr_i.abs()
            z_prev = z_all
            if valid_bt is None:
                vb, vf = None, None
                step_max = torch.maximum(abs_e.max(), abs_i.max())
                n_clamped = n_clamped + (abs_e > core.pop_e.v_clamp).to(dtype).sum() + (abs_i > core.pop_i.v_clamp).to(dtype).sum()
                ve, vi, ae, ai, re, ri, ze, zi, tr = ve_n, vi_n, ae_n, ai_n, re_n, ri_n, z_e, z_i, tr_n
                spk_e = spk_e + z_e.detach(); spk_i = spk_i + z_i.detach(); win_spk = win_spk + z_e.detach()
            else:
                vb = valid_bt[:, t].unsqueeze(1)
                vf = vb.to(dtype)
                step_max = torch.maximum((abs_e * vf).max(), (abs_i * vf).max())
                n_clamped = n_clamped + ((abs_e > core.pop_e.v_clamp).to(dtype) * vf).sum() + ((abs_i > core.pop_i.v_clamp).to(dtype) * vf).sum()
                ve, vi = torch.where(vb, ve_n, ve), torch.where(vb, vi_n, vi)
                ae, ai = torch.where(vb, ae_n, ae), torch.where(vb, ai_n, ai)
                re, ri = torch.where(vb, re_n, re), torch.where(vb, ri_n, ri)
                ze, zi = torch.where(vb, z_e, ze), torch.where(vb, z_i, zi)
                tr = torch.where(vb, tr_n, tr)
                spk_e = spk_e + z_e.detach() * vf; spk_i = spk_i + z_i.detach() * vf
                win_spk = win_spk + z_e.detach() * vf
            max_abs_v = torch.maximum(max_abs_v, step_max.detach())
            z_all = torch.cat([ze, zi], dim=1)
            if collect_spikes:
                sp_e_l.append(z_e if vf is None else z_e * vf)
                sp_i_l.append(z_i if vf is None else z_i * vf)

            if flags.fast:
                mod_t = ones_b if modulation is None else modulation[:, t].to(dtype)
                new_f = self.fast.update(fast_st, torch.cat([z_e, z_i], dim=1), z_prev, mod_t, core.rec_mask)
                if vb is None:
                    fast_st = new_f
                else:
                    fast_st = FastState(torch.where(vb.unsqueeze(2), new_f.delta, fast_st.delta),
                                        torch.where(vb, new_f.elig, fast_st.elig))
            if flags.wm:
                m_new, g = self.wm.step(tr, m_wm)
                m_wm = m_new if vb is None else torch.where(vb, m_new, m_wm)
                wm_gate_last = g.mean(dim=1)

            if cfg.core.finite_check_every > 0 and (t + 1) % cfg.core.finite_check_every == 0:
                core._check_running(max_abs_v, t + 1)

            if (t + 1) % sps == 0:                                                 # ---- window end ----
                w = (t + 1) // sps - 1
                summary = win_spk / float(sps)
                win_ok = torch.ones(B, dtype=torch.bool, device=x.device) if vb is None else vb.squeeze(1)
                if flags.epi_read:
                    rd = self.epi.read(store, summary)
                    r_vec = rd.retrieved.to(dtype)
                    sc_l.append(rd.score); val_l.append(rd.valid); idx_l.append(rd.index)
                else:
                    r_vec = torch.zeros(B, NE, device=x.device, dtype=dtype)
                    sc_l.append(torch.zeros(B, device=x.device, dtype=dtype))
                    val_l.append(torch.zeros(B, dtype=torch.bool, device=x.device))
                    idx_l.append(torch.full((B,), -1, dtype=torch.long, device=x.device))
                feats = [tr]
                if cfg.head_use_adaptation:
                    feats.append(ae)
                feats.append(m_wm if flags.wm else torch.zeros(B, cfg.wm_units, device=x.device, dtype=dtype))
                feats.append(r_vec)
                lg = self.head(torch.cat(feats, dim=1))
                logits_l.append(lg * win_ok.unsqueeze(1).to(dtype))
                rates_l.append(summary.detach() * win_ok.unsqueeze(1).to(dtype))
                gate_l.append(wm_gate_last.detach() if flags.wm else torch.zeros(B, device=x.device, dtype=dtype))
                if flags.epi_write:
                    wmask = has_prev & win_ok
                    if write_mask is not None:
                        wmask = wmask & write_mask[:, w].to(torch.bool)
                    # evaluation-only id of the KEY window of this write (window w-1); (B,) ids apply to every write
                    md = None if meta_ids is None else (meta_ids if meta_ids.dim() == 1 else meta_ids[:, max(w - 1, 0)])
                    store = self.epi.write(store, prev_sum, summary.detach(), wmask, md)
                prev_sum = torch.where(win_ok.unsqueeze(1), summary.detach(), prev_sum)
                has_prev = has_prev | win_ok
                win_spk = torch.zeros_like(win_spk)

        core._check_running(max_abs_v, Tn)
        logits = torch.stack(logits_l, dim=1)
        if not bool(torch.isfinite(logits).all()):
            raise NumericalInstabilityError("NIESystem: non-finite logits (no values were replaced)")
        for nm, tn in (("v_e", ve), ("v_i", vi), ("a_e", ae), ("trace", tr), ("wm", m_wm), ("fast.delta", fast_st.delta)):
            if not bool(torch.isfinite(tn).all()):
                raise NumericalInstabilityError(f"NIESystem: non-finite final state '{nm}'")
        n_valid = (valid_bt.sum(dim=1) if valid_bt is not None
                   else torch.full((B,), Tn, device=x.device, dtype=torch.long)).to(dtype)
        spk = torch.cat([spk_e, spk_i], dim=1)
        core_rates = (spk / n_valid.clamp(min=1.0).unsqueeze(1)).detach()
        total_valid = float(n_valid.sum())
        d_abs = fast_st.delta.detach().abs()
        stats = {"max_abs_v": float(max_abs_v), "clamp_fraction": float(n_clamped) / max(total_valid * N, 1.0),
                 "n_valid_steps": int(total_valid), "fast_mean_abs": float(d_abs.mean()),
                 "fast_max_abs": float(d_abs.max()),
                 "fast_frac_at_bound": float((d_abs >= self.fast.bound - 1e-9).to(dtype).mean())}
        do_track = track_homeostasis
        if do_track is None:
            do_track = core.cfg.homeostasis_enabled and (self.training or core.cfg.track_homeostasis_in_eval)
        if do_track and total_valid > 0:
            core.homeostasis.observe(spk.sum(dim=0) / total_valid)
        new_core = NIEState(v_e=ve, v_i=vi, a_e=ae, a_i=ai, r_e=re, r_i=ri, z_e=ze, z_i=zi, trace=tr)
        new_state = SystemState(new_core, fast_st, m_wm, store, prev_sum, has_prev)
        return SystemOutput(logits=logits, state=new_state, window_rates=torch.stack(rates_l, dim=1),
                            epi_score=torch.stack(sc_l, dim=1), epi_valid=torch.stack(val_l, dim=1),
                            epi_index=torch.stack(idx_l, dim=1), wm_gate=torch.stack(gate_l, dim=1),
                            core_rates=core_rates, stats=stats,
                            spikes_e=torch.stack(sp_e_l, 1) if collect_spikes else None,
                            spikes_i=torch.stack(sp_i_l, 1) if collect_spikes else None)


# ----------------------------------------------------------------------------------------
# Data bridge, loss, metrics, training
# ----------------------------------------------------------------------------------------
def encode_symbols(symbols: np.ndarray, vocab: int, sps: int, device=None, dtype=torch.float32) -> torch.Tensor:
    """(B, S) int symbols -> (B, S*sps, V) one-hot input held for `sps` steps.  Only the CURRENT symbol is
    present at its own window: the next-symbol target never appears in the input at its prediction time."""
    s = torch.as_tensor(symbols, dtype=torch.long, device=device)
    oh = F.one_hot(s, vocab).to(dtype)
    return oh.repeat_interleave(sps, dim=1)


def batch_to_torch(batch: SeqBatch, cfg: Batch2Config, device=None) -> Dict[str, torch.Tensor]:
    dtype = getattr(torch, cfg.core.dtype)
    sps = cfg.steps_per_symbol
    return {"x": encode_symbols(batch.symbols, cfg.vocab, sps, device, dtype),
            "lengths": torch.as_tensor(batch.lengths * sps, dtype=torch.long, device=device),
            "targets": torch.as_tensor(batch.targets, dtype=torch.long, device=device),
            "mask": torch.as_tensor(batch.mask, dtype=torch.bool, device=device)}


def masked_ce(logits: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor,
              reduction: str = "mean") -> torch.Tensor:
    """Cross entropy at determinate positions only.  reduction='per_seq' returns (B,) mean loss per sequence."""
    B, S, V = logits.shape
    safe_t = targets.clamp(min=0)
    ce = F.cross_entropy(logits.reshape(B * S, V), safe_t.reshape(B * S), reduction="none").view(B, S)
    m = (mask & (targets >= 0)).to(ce.dtype)
    if reduction == "per_seq":
        return (ce * m).sum(1) / m.sum(1).clamp(min=1.0)
    return (ce * m).sum() / m.sum().clamp(min=1.0)


@torch.no_grad()
def evaluate(system: NIESystem, batch: SeqBatch, flags: Optional[Flags] = None,
             device=None, chunk: int = 64) -> Dict[str, float]:
    was = system.training
    system.eval()
    preds, tgts, nll_sum, n = [], [], 0.0, 0
    for i in range(0, batch.B, chunk):
        sub = batch.subset(range(i, min(i + chunk, batch.B)))
        d = batch_to_torch(sub, system.cfg, device)
        out = system(d["x"], d["lengths"], flags=flags)
        m = d["mask"] & (d["targets"] >= 0)
        preds.append(out.logits.argmax(-1)[m].cpu().numpy()); tgts.append(d["targets"][m].cpu().numpy())
        nll_sum += float(masked_ce(out.logits, d["targets"], d["mask"]) * m.sum()); n += int(m.sum())
    system.train(was)
    res = T.accuracy_metrics(np.concatenate(preds), np.concatenate(tgts), system.cfg.vocab)
    res["nll"] = nll_sum / max(n, 1)
    return res


def trainable_parameters(system: NIESystem, freeze_core: bool = False) -> List[nn.Parameter]:
    params = [p for p in system.parameters() if p.requires_grad]
    if freeze_core:
        core_ids = {id(p) for p in system.core.parameters()}
        params = [p for p in params if id(p) not in core_ids]
    return params


def train_loop(system: NIESystem, sampler: Callable[[np.random.RandomState, int], SeqBatch], iters: int,
               data_seed: int, batch_size: int = 12, lr: float = 3e-3, flags: Optional[Flags] = None,
               freeze_core: bool = False, grad_clip: float = 5.0, use_homeostasis: bool = True,
               replay_source: Optional["ReplayBuffer"] = None, replay_rng_seed: int = 0,
               replay_weight: float = 1.0, replay_batch: int = 8, record_to: Optional["ReplayBuffer"] = None,
               device=None, log_every: int = 0) -> Dict[str, List[float]]:
    """Surrogate-gradient BPTT on masked next-symbol cross entropy.  The new-task data stream depends only on
    `data_seed`; replay sampling uses its own RNG so replay ON/OFF see identical new-task batches."""
    params = trainable_parameters(system, freeze_core)
    for p in system.parameters():
        if freeze_core and any(p is q for q in system.core.parameters()):
            p.requires_grad_(False)
    opt = torch.optim.Adam(params, lr=lr)
    rng = np.random.RandomState(data_seed)
    rrng = np.random.RandomState(replay_rng_seed)
    system.train()
    hist = {"loss": [], "replay_loss": []}
    for it in range(iters):
        batch = sampler(rng, batch_size)
        d = batch_to_torch(batch, system.cfg, device)
        out = system(d["x"], d["lengths"], flags=flags)
        loss = masked_ce(out.logits, d["targets"], d["mask"])
        total = loss
        rl = 0.0
        if replay_source is not None and len(replay_source) > 0:
            rb = replay_source.sample(rrng, replay_batch)
            rd = batch_to_torch(rb, system.cfg, device)
            rout = system(rd["x"], rd["lengths"], flags=flags)
            rloss = masked_ce(rout.logits, rd["targets"], rd["mask"])
            total = total + replay_weight * rloss
            rl = float(rloss)
        opt.zero_grad()
        total.backward()
        for p in params:
            if p.grad is not None and not bool(torch.isfinite(p.grad).all()):
                raise NumericalInstabilityError("non-finite gradient during training")
        torch.nn.utils.clip_grad_norm_(params, grad_clip)
        opt.step()
        if use_homeostasis:
            system.homeostasis_step()
        if record_to is not None:
            record_to.record(batch, masked_ce(out.logits.detach(), d["targets"], d["mask"], "per_seq").cpu().numpy())
        hist["loss"].append(float(loss)); hist["replay_loss"].append(rl)
        if log_every and (it + 1) % log_every == 0:
            print(f"    it {it + 1}/{iters} loss {float(loss):.4f}")
    return hist


# ----------------------------------------------------------------------------------------
# Replay and consolidation
# ----------------------------------------------------------------------------------------
class ReplayBuffer:
    """Records OBSERVED input streams (symbols + the next-symbol targets that are part of the same stream).
    Capacity-limited reservoir.  `policy='high_loss'` stores only the highest-loss fraction of each batch."""

    def __init__(self, capacity: int, policy: str = "all", frac: float = 0.5, seed: int = 0):
        if capacity < 1 or policy not in ("all", "high_loss") or not 0 < frac <= 1:
            raise ValueError("invalid ReplayBuffer arguments")
        self.capacity, self.policy, self.frac = capacity, policy, frac
        self.rng = np.random.RandomState(seed)
        self.items: List[Dict[str, object]] = []
        self.seen = 0
        self.task: Optional[str] = None

    def __len__(self) -> int:
        return len(self.items)

    def record(self, batch: SeqBatch, per_seq_loss: Optional[np.ndarray] = None) -> int:
        self.task = batch.task
        idx = np.arange(batch.B)
        if self.policy == "high_loss":
            if per_seq_loss is None:
                raise ValueError("high_loss policy needs per_seq_loss")
            k = max(1, int(round(self.frac * batch.B)))
            idx = np.argsort(-np.asarray(per_seq_loss))[:k]
        stored = 0
        for b in idx:
            item = {"symbols": batch.row(int(b)).copy(), "targets": batch.targets[b, : batch.lengths[b]].copy(),
                    "mask": batch.mask[b, : batch.lengths[b]].copy(),
                    "hash": T.stable_hash(batch.row(int(b)))}
            self.seen += 1
            if len(self.items) < self.capacity:
                self.items.append(item); stored += 1
            else:
                j = self.rng.randint(self.seen)
                if j < self.capacity:
                    self.items[j] = item; stored += 1
        return stored

    def sample(self, rng: np.random.RandomState, n: int) -> SeqBatch:
        if not self.items:
            raise ValueError("replay buffer is empty")
        pick = [self.items[i] for i in rng.randint(len(self.items), size=n)]
        S = max(len(p["symbols"]) for p in pick)
        sym = np.full((n, S), T.BLANK, dtype=np.int64)
        tgt = np.full((n, S), -1, dtype=np.int64)
        msk = np.zeros((n, S), dtype=bool)
        lens = np.zeros(n, dtype=np.int64)
        for b, p in enumerate(pick):
            L = len(p["symbols"])
            sym[b, :L] = p["symbols"]; tgt[b, :L] = p["targets"]; msk[b, :L] = p["mask"]; lens[b] = L
        return SeqBatch(sym, lens, tgt, msk, self.task or "replay")

    def hashes(self) -> set:
        return {int(i["hash"]) for i in self.items}

    def assert_disjoint_from(self, held_out: SeqBatch) -> None:
        overlap = self.hashes() & set(T.seq_hashes(held_out))
        if overlap:
            raise AssertionError(f"replay buffer shares {len(overlap)} sequence(s) with the evaluation set")


class Consolidator:
    """Consolidation interface: one optimizer step on (new-task loss + w * replay loss).  Slow weights
    receive only the BPTT gradient; the episodic store and fast state are untouched by this step."""

    def __init__(self, system: NIESystem, buffer: ReplayBuffer, lr: float = 3e-3, weight: float = 1.0):
        self.system, self.buffer, self.weight = system, buffer, weight
        self.opt = torch.optim.Adam(trainable_parameters(system), lr=lr)

    def step(self, new_batch: Optional[SeqBatch], rng: np.random.RandomState, n_replay: int = 8,
             flags: Optional[Flags] = None) -> Dict[str, float]:
        self.system.train()
        total, info = 0.0, {}
        loss = None
        if new_batch is not None:
            d = batch_to_torch(new_batch, self.system.cfg)
            out = self.system(d["x"], d["lengths"], flags=flags)
            l_new = masked_ce(out.logits, d["targets"], d["mask"])
            loss = l_new; info["new"] = float(l_new)
        if len(self.buffer) > 0:
            rd = batch_to_torch(self.buffer.sample(rng, n_replay), self.system.cfg)
            rout = self.system(rd["x"], rd["lengths"], flags=flags)
            l_rep = masked_ce(rout.logits, rd["targets"], rd["mask"])
            loss = self.weight * l_rep if loss is None else loss + self.weight * l_rep
            info["replay"] = float(l_rep)
        if loss is None:
            raise ValueError("nothing to consolidate")
        self.opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable_parameters(system), 5.0)
        self.opt.step(); self.system.homeostasis_step()
        return info


# ----------------------------------------------------------------------------------------
# Experiment helpers
# ----------------------------------------------------------------------------------------
def make_core_config(seed: int, vocab: int = VOCAB, n_neurons: int = 64, **kw) -> NIEConfig:
    base = dict(n_neurons=n_neurons, ei_ratio=0.8, input_dim=vocab, output_dim=vocab,
                tau_mem_e=(5.0, 40.0), tau_mem_i=(3.0, 15.0), tau_adapt_e=(30.0, 300.0),
                tau_adapt_i=(20.0, 100.0), connection_prob=0.5, recurrent_scale=0.9, input_gain=12.0,
                seed=seed, dtype="float32")
    base.update(kw)
    return NIEConfig(**base)


def make_system(seed: int, n_neurons: int = 64, sps: int = 6, core_kw: Optional[dict] = None, **kw) -> NIESystem:
    torch.manual_seed(seed)                     # WM / head / any default-initialised module use this seed
    ckw = dict(core_kw or {})
    ckw.pop("seed", None)                       # the core seed is always `seed`
    cfg = Batch2Config(core=make_core_config(seed, n_neurons=n_neurons, **ckw),
                       steps_per_symbol=sps, **kw)
    return NIESystem(cfg)


def _mean_std(xs) -> str:
    xs = [x for x in xs if x == x]
    if not xs:
        return "n/a"
    return f"{np.mean(xs):.3f} +/- {np.std(xs):.3f} (n={len(xs)})"


MIN_SEED_GAIN = 0.02     # pre-registered thresholds for experiment verdicts
MEAN_GAIN = 0.05
FORGET_MIN = 0.05        # E5: task-A accuracy must drop by at least this much (no replay) before replay is judged


def verdict(diffs: List[float], what: str) -> str:
    n = len(diffs)
    if n == 0:
        return "NOT RUN"
    mean = float(np.mean(diffs))
    if min(diffs) > MIN_SEED_GAIN and mean >= MEAN_GAIN:
        return f"SUPPORTED (indicative, n={n}): {what}; per-seed gains {['%.3f' % d for d in diffs]}"
    if mean <= MIN_SEED_GAIN:
        return f"NOT SUPPORTED: {what}; mean gain {mean:.3f}, per-seed {['%.3f' % d for d in diffs]}"
    return f"INCONCLUSIVE: {what}; mean gain {mean:.3f}, per-seed {['%.3f' % d for d in diffs]}"


PROFILES = {"quick": {"seeds": [0], "iters": 40, "eval_n": 96},
            "validate": {"seeds": [0, 1, 2, 3, 4], "iters": 100, "eval_n": 240, "sizes": (2, 3)},
            "standard": {"seeds": [0, 1, 2], "iters": 250, "eval_n": 240}}


# ----------------------------------------------------------------------------------------
# Experiments (each returns a dict; they REPORT outcomes, they do not assert a positive result)
# ----------------------------------------------------------------------------------------
def exp_temporal(profile: str) -> Dict[str, object]:
    P = PROFILES[profile]
    off = Flags(fast=False, wm=False, epi_read=False, epi_write=False)
    rows = {"trained": [], "frozen_core": []}
    base = {}
    for seed in P["seeds"]:
        sampler = lambda r, B: T.gen_motif(r, B, lags=(0, 1))
        tr_ref = T.gen_motif(np.random.RandomState(1000 + seed), 400, lags=(0, 1))
        tests = {f"lag{lg}": T.gen_motif(np.random.RandomState(2000 + seed), P["eval_n"], lags=(lg,), heldout=True)
                 for lg in (0, 1, 2, 3)}
        assert not (set(T.seq_hashes(tr_ref)) & set(T.seq_hashes(tests["lag0"]))), "train/test overlap"
        for name, freeze in (("trained", False), ("frozen_core", True)):
            sysm = make_system(seed)
            train_loop(sysm, sampler, P["iters"], data_seed=seed, flags=off, freeze_core=freeze,
                       use_homeostasis=not freeze)     # frozen control: thresholds frozen too
            rows[name].append({k: evaluate(sysm, v, off)["acc"] for k, v in tests.items()})
        base[seed] = {k: (T.ngram1_baseline(tr_ref, v)["accuracy"], T.persistence_accuracy(v)) for k, v in tests.items()}
    out = {"rows": rows, "baselines": base, "lines": []}
    for k in ("lag0", "lag1", "lag2", "lag3"):
        t_ = [r[k] for r in rows["trained"]]; f_ = [r[k] for r in rows["frozen_core"]]
        g1 = np.mean([b[k][0] for b in base.values()]); pe = np.mean([b[k][1] for b in base.values()])
        out["lines"].append(f"held-out combos {k}: trained {_mean_std(t_)} | frozen random core {_mean_std(f_)} | "
                            f"1-gram optimum {g1:.3f} | persistence {pe:.3f}")
    gains = [r["lag1"] - base[s]["lag1"][0] for r, s in zip(rows["trained"], P["seeds"])]
    out["verdict"] = verdict(gains, "trained system beats the last-symbol-only optimum on held-out combos (lag1)")
    return out


def exp_fast(profile: str) -> Dict[str, object]:
    P = PROFILES[profile]
    on_f = Flags(fast=True, wm=False, epi_read=False, epi_write=False)
    off_f = Flags(fast=False, wm=False, epi_read=False, epi_write=False)
    res = {"on": [], "off": [], "on_lesioned": [], "loss_on": [], "loss_off": []}
    for seed in P["seeds"]:
        sampler = lambda r, B: T.gen_pa(r, B, 3, "train")
        test = T.gen_pa(np.random.RandomState(3000 + seed), P["eval_n"], 3, "test")
        pa_train = T.gen_pa(np.random.RandomState(3500 + seed), 400, 3, "train")
        T.assert_pa_disjoint(pa_train, test)     # held-out cue->value MAPPINGS (hence held-out sequences too)
        m_on, m_off = make_system(seed), make_system(seed)
        for (a, b) in zip(m_on.parameters(), m_off.parameters()):
            assert torch.equal(a, b), "ON/OFF models must start identical"
        res["loss_on"].append(_tail(train_loop(m_on, sampler, P["iters"], seed, flags=on_f)))
        res["loss_off"].append(_tail(train_loop(m_off, sampler, P["iters"], seed, flags=off_f)))
        res["on"].append(evaluate(m_on, test, on_f)["acc"])
        res["off"].append(evaluate(m_off, test, off_f)["acc"])
        res["on_lesioned"].append(evaluate(m_on, test, off_f)["acc"])
    chance = 1 / 3
    g1 = T.ngram1_baseline(T.gen_pa(np.random.RandomState(1), 400, 3, "train"),
                           T.gen_pa(np.random.RandomState(2), 400, 3, "test"))["accuracy"]
    diffs = [a - b for a, b in zip(res["on"], res["off"])]
    return {"res": res, "lines": [f"[held-out MAPPINGS] plasticity ON {_mean_std(res['on'])} | OFF (trained with OFF) {_mean_std(res['off'])} | "
                                  f"ON-trained, plasticity lesioned at test {_mean_std(res['on_lesioned'])} | "
                                  f"chance {chance:.3f}, 1-gram optimum {g1:.3f}",
                                  f"train loss (mean of last 10 iters) ON {_mean_std(res['loss_on'])} | OFF {_mean_std(res['loss_off'])} "
                                  f"(uniform over 3 values = {math.log(3):.3f})"],
            "verdict": verdict(diffs, "fast plasticity ON beats OFF on held-out paired-associate episodes")}


def _recall_chunked(system: NIESystem, batch: SeqBatch, flags: Flags, mutate: Optional[str]) -> float:
    """Run [cue + delay] then [QUERY, item] as two chunks with state carried; optionally lesion between."""
    system.eval()
    correct, n = 0, 0
    by_delay: Dict[int, List[int]] = {}
    for b, d in enumerate(batch.info["delay"]):
        by_delay.setdefault(d, []).append(b)
    with torch.no_grad():
        for d, idx in by_delay.items():
            sub = batch.subset(idx)
            dd = batch_to_torch(sub, system.cfg)
            sps = system.cfg.steps_per_symbol
            cut = (1 + d) * sps
            o1 = system(dd["x"][:, :cut], flags=flags, track_homeostasis=False)
            st = o1.state
            if mutate == "zero_wm":
                st = SystemState(st.core, st.fast, torch.zeros_like(st.wm), st.epi, st.prev_summary, st.has_prev)
            elif mutate == "reset_core":
                fresh = system.new_state(sub.B)
                st = SystemState(fresh.core, st.fast, st.wm, st.epi, st.prev_summary, st.has_prev)
            o2 = system(dd["x"][:, cut:], state=st, flags=flags, track_homeostasis=False)
            pred = o2.logits[:, 0].argmax(-1)
            tgt = dd["targets"][:, d + 1]
            correct += int((pred == tgt).sum()); n += len(idx)
    return correct / max(n, 1)


def exp_wm(profile: str) -> Dict[str, object]:
    P = PROFILES[profile]
    wm_on = Flags(fast=False, wm=True, epi_read=False, epi_write=False)
    wm_off = Flags(fast=False, wm=False, epi_read=False, epi_write=False)
    train_delays, test_delays = (1, 2, 3), (1, 3, 5, 8)
    table = {k: {d: [] for d in test_delays} for k in ("wm_on", "wm_off", "on_zero_wm", "on_reset_core")}
    wm_loss = {"on": [], "off": []}
    for seed in P["seeds"]:
        sampler = lambda r, B: T.gen_recall(r, B, train_delays)
        m_on, m_off = make_system(seed), make_system(seed)
        wm_loss["on"].append(_tail(train_loop(m_on, sampler, P["iters"], seed, flags=wm_on)))
        wm_loss["off"].append(_tail(train_loop(m_off, sampler, P["iters"], seed, flags=wm_off)))
        for d in test_delays:
            tb = T.gen_recall(np.random.RandomState(4000 + seed + d), P["eval_n"], (d,))
            table["wm_on"][d].append(_recall_chunked(m_on, tb, wm_on, None))
            table["wm_off"][d].append(_recall_chunked(m_off, tb, wm_off, None))
            table["on_zero_wm"][d].append(_recall_chunked(m_on, tb, wm_on, "zero_wm"))
            table["on_reset_core"][d].append(_recall_chunked(m_on, tb, wm_on, "reset_core"))
    lines = [f"delay {d} windows: WM-on {_mean_std(table['wm_on'][d])} | WM-off {_mean_std(table['wm_off'][d])} | "
             f"on-trained, WM zeroed {_mean_std(table['on_zero_wm'][d])} | core reset {_mean_std(table['on_reset_core'][d])}"
             f"{'  (trained delays)' if d in train_delays else '  (UNSEEN delay)'}  chance 0.250" for d in test_delays]
    diffs = [a - b for a, b in zip(table["wm_on"][3], table["wm_off"][3])]
    lines.append(f"train loss (mean of last 10 iters) WM-on {_mean_std(wm_loss['on'])} | WM-off {_mean_std(wm_loss['off'])} "
                 f"(uniform over 4 items = {math.log(4):.3f})")
    return {"table": table, "lines": lines, "verdict": verdict(diffs, "WM-on beats WM-off at delay 3")}


def episodic_protocol(profile: str) -> Dict[str, object]:
    """Mechanism protocol on neural keys from the (untrained, fixed) core: exact / noisy cue retrieval, load,
    capacity eviction, intervening episodes.  `meta` ids are evaluation-only."""
    sysm = make_system(0, core_kw={"seed": 0})
    sysm.eval()
    sps = sysm.cfg.steps_per_symbol
    NE = sysm.core.NE
    h, c = 4, 2                                         # prefix windows (key), continuation windows (value)
    key_dim = h * NE
    mem = EpisodicMemory(key_dim, c * NE, capacity=32, topk=1)
    rng = np.random.RandomState(7)

    def experience(n):
        seen, rows = set(), []
        while len(rows) < n:
            s = tuple(int(v) for v in rng.randint(0, 15, size=h + c))
            if s[:h] not in seen:
                seen.add(s[:h]); rows.append(s)
        return rows

    def summaries(rows, noise=0.0, seed=0):
        arr = np.array(rows, dtype=np.int64)
        x = encode_symbols(arr, sysm.cfg.vocab, sps)
        if noise > 0:
            g = torch.Generator().manual_seed(seed)
            x = (x + noise * torch.randn(x.shape, generator=g)).clamp(min=0)
        with torch.no_grad():
            out = sysm(x, flags=Flags(False, False, False, False), track_homeostasis=False)
        w = out.window_rates                               # (n, h+c, NE)
        return w[:, :h].reshape(len(rows), -1), w[:, h:].reshape(len(rows), -1)

    lines, results = [], {}
    for load in (4, 16, 32):
        rows = experience(load)
        k, v = summaries(rows)
        st = mem.init_store(1, "cpu", k.dtype)
        for i in range(load):
            st = mem.write(st, k[i:i + 1], v[i:i + 1], meta=torch.tensor([i]))
        for noise in (0.0, 0.3, 0.6):
            kq, _ = summaries(rows, noise=noise, seed=11)
            ok = 0
            for i in range(load):
                rd = mem.read(st, kq[i:i + 1])
                ok += int(rd.valid[0]) and int(st.meta[0, int(rd.index[0])]) == i
            results[(load, noise)] = ok / load
            lines.append(f"load {load:2d} noise {noise:.1f}: top-1 retrieval of the correct stored episode "
                         f"{ok / load:.2f} (chance {1 / load:.2f})")
    # capacity + intervening episodes (FIFO): target written first, then J others
    rows = experience(48)
    k, v = summaries(rows)
    for J in (8, 31, 40):
        st = mem.init_store(1, "cpu", k.dtype)
        for i in range(J + 1):
            st = mem.write(st, k[i:i + 1], v[i:i + 1], meta=torch.tensor([i]))
        rd = mem.read(st, k[0:1])
        found = bool(rd.valid[0]) and int(st.meta[0, int(rd.index[0])]) == 0
        results[("after", J)] = found
        lines.append(f"episode 0 queried after {J} intervening writes (capacity 32): retrieved={found} "
                     f"(expected {J < 32})")
    return {"results": results, "lines": lines}


def exp_episodic(profile: str) -> Dict[str, object]:
    P = PROFILES[profile]
    on = Flags(fast=False, wm=False, epi_read=True, epi_write=True)
    off = Flags(fast=False, wm=False, epi_read=False, epi_write=False)
    res = {"on": [], "off": [], "on_lesioned": [], "loss_on": [], "loss_off": []}
    for seed in P["seeds"]:
        sampler = lambda r, B: T.gen_pa(r, B, 3, "train")
        test = T.gen_pa(np.random.RandomState(5000 + seed), P["eval_n"], 3, "test")
        T.assert_pa_disjoint(T.gen_pa(np.random.RandomState(5500 + seed), 400, 3, "train"), test)   # held-out MAPPINGS
        m_on, m_off = make_system(seed), make_system(seed)
        res["loss_on"].append(_tail(train_loop(m_on, sampler, P["iters"], seed, flags=on)))
        res["loss_off"].append(_tail(train_loop(m_off, sampler, P["iters"], seed, flags=off)))
        res["on"].append(evaluate(m_on, test, on)["acc"])
        res["off"].append(evaluate(m_off, test, off)["acc"])
        res["on_lesioned"].append(evaluate(m_on, test, off)["acc"])
    diffs = [a - b for a, b in zip(res["on"], res["off"])]
    return {"res": res, "lines": [f"[held-out MAPPINGS] episodic ON {_mean_std(res['on'])} | OFF {_mean_std(res['off'])} | "
                                  f"ON-trained, memory lesioned at test {_mean_std(res['on_lesioned'])} | uniform-over-3 chance 0.333 "
                                  f"(note: a memory-less model trained on OTHER mappings is not at 0.333 -- see the focused validation "
                                  f"for the prior-only baseline)",
                                  f"train loss (mean of last 10 iters) ON {_mean_std(res['loss_on'])} | OFF {_mean_std(res['loss_off'])}"],
            "verdict": verdict(diffs, "episodic memory ON beats OFF on held-out paired-associate episodes")}


def replay_assessment(rows: List[Dict[str, float]], seeds: List[int]) -> Dict[str, object]:
    """Pure-Python judgement of the replay experiment.  Forgetting is measured FIRST: replay is only judged on
    seeds where task A was actually learned (before_B > 1-gram optimum + MIN_SEED_GAIN) AND accuracy dropped by
    at least FORGET_MIN after task B without replay.  With no such seed the verdict is INCONCLUSIVE, never
    'NOT SUPPORTED'.  Forgetting magnitude and replay retention gain are reported separately."""
    forgetting = [r["before_B"] - r["no_replay"] for r in rows]
    gains = [r["replay"] - r["no_replay"] for r in rows]
    learned = [r["before_B"] > r["g1"] + MIN_SEED_GAIN for r in rows]
    eligible = [i for i in range(len(rows)) if learned[i] and forgetting[i] >= FORGET_MIN]
    lines = [f"seed {s}: task-A held-out acc before B {r['before_B']:.3f} (1-gram optimum {r['g1']:.3f}) | after B without "
             f"replay {r['no_replay']:.3f} | after B with replay {r['replay']:.3f} | forgetting {f:+.3f} | "
             f"replay retention gain {g:+.3f}" for s, r, f, g in zip(seeds, rows, forgetting, gains)]
    lines.append(f"forgetting (A acc before B minus after B, no replay): {_mean_std(forgetting)}")
    lines.append(f"replay retention gain (with replay minus without): {_mean_std(gains)}")
    lines.append(f"seeds where task A was learned and forgetting >= {FORGET_MIN}: {len(eligible)}/{len(rows)}")
    if not eligible:
        why = ("task A was not learned above the 1-gram optimum on any seed" if not any(learned)
               else f"no seed showed forgetting >= {FORGET_MIN} without replay")
        verdict_s = (f"INCONCLUSIVE: {why}; replay cannot be assessed (this is NOT evidence against replay)")
    else:
        verdict_s = verdict([gains[i] for i in eligible],
                            f"replay improves retention of task A (judged on {len(eligible)}/{len(rows)} seeds that "
                            f"showed forgetting >= {FORGET_MIN})")
    return {"forgetting": forgetting, "gains": gains, "eligible": eligible, "lines": lines, "verdict": verdict_s}


def exp_replay(profile: str) -> Dict[str, object]:
    P = PROFILES[profile]
    flags = Flags(fast=False, wm=True, epi_read=False, epi_write=False)
    rows = []
    for seed in P["seeds"]:
        sA = lambda r, B: T.gen_motif(r, B, lags=(0, 1))
        sB = lambda r, B: T.gen_recall(r, B, (1, 2, 3))
        testA = T.gen_motif(np.random.RandomState(6000 + seed), P["eval_n"], lags=(0, 1), heldout=True)
        refA = T.gen_motif(np.random.RandomState(6500 + seed), 400, lags=(0, 1))
        g1 = T.ngram1_baseline(refA, testA)["accuracy"]
        base = make_system(seed)
        buf = ReplayBuffer(capacity=256, policy="all", seed=seed)
        train_loop(base, sA, P["iters"], seed, flags=flags, record_to=buf)
        buf.assert_disjoint_from(testA)
        accA0 = evaluate(base, testA, flags)["acc"]
        state0 = {k: v.clone() for k, v in base.state_dict().items()}
        outs = {}
        for name, use in (("no_replay", False), ("replay", True)):
            m = make_system(seed)
            m.load_state_dict(state0)
            train_loop(m, sB, P["iters"], seed + 100, flags=flags,
                       replay_source=buf if use else None, replay_rng_seed=seed + 7)
            outs[name] = evaluate(m, testA, flags)["acc"]
        rows.append({"before_B": accA0, "g1": g1, **outs})
    res = replay_assessment(rows, P["seeds"])
    return {"rows": rows, **res}


def _tail(hist: Dict[str, List[float]], k: int = 10) -> float:
    """Mean of the last k training losses (diagnostic: shows whether training moved the loss at all)."""
    xs = hist["loss"][-k:]
    return float(np.mean(xs)) if xs else float("nan")


def roll_store(store: EpisodicStore, shift: int = 1) -> EpisodicStore:
    """Cross-episode memory swap: batch element i receives the store of element (i - shift) mod B.
    Functional (returns new tensors).  Used only by the causal control, never during training."""
    return EpisodicStore(*(torch.roll(t, shifts=shift, dims=0)
                           for t in (store.keys, store.values, store.valid, store.age, store.meta, store.ptr)))


@torch.no_grad()
def pa_causal_eval(system: NIESystem, batch: SeqBatch, n_pairs: int, chunk: int = 64) -> Dict[str, float]:
    """Causal / retrieval audit of episodic memory on paired-associate episodes (held-out mappings).

    Protocol per episode: run the STUDY block (2n symbols) with episodic read+write ON, then the PROBE block with
    the store FROZEN (read only), in three variants that differ ONLY in what the memory contains/does:
      own      : the episode's own store                       (headline protocol)
      swapped  : store replaced by another episode's store     (causal control)
      lesion   : memory read switched off                      (ablation)
    Reported over probe-cue positions:
      own / swapped_own / lesion      accuracy against the episode's OWN targets
      donor_follow                    under 'swapped', fraction of positions (where donor and own targets differ) at which
                                      the prediction equals the DONOR episode's answer -> output follows retrieved content
      valid                           fraction of probe cues at which a retrieval happened (store non-empty, score ok)
      correct                         fraction of probe cues whose retrieved slot was written for the SAME cue symbol
                                      (uses the EVALUATION-ONLY `meta` ids; the model never reads them)
    """
    B = batch.B
    if B < 2:
        raise ValueError("pa_causal_eval needs at least 2 episodes (the swap needs a donor)")
    was = system.training
    system.eval()
    sps, n = system.cfg.steps_per_symbol, n_pairs
    cut = 2 * n * sps
    study_f, probe_f, off_f = Flags(False, False, True, True), Flags(False, False, True, False), Flags(False, False, False, False)
    tot = {"pos": 0, "own": 0, "swp": 0, "les": 0, "diff": 0, "follow": 0, "valid": 0, "correct": 0}
    for idx in np.array_split(np.arange(B), max(1, B // chunk)):
        sub = batch.subset(idx)
        m = sub.B
        d = batch_to_torch(sub, system.cfg)
        meta = torch.as_tensor(sub.symbols, dtype=torch.long)
        o1 = system(d["x"][:, :cut], flags=study_f, meta_ids=meta[:, : 2 * n], track_homeostasis=False)
        st = o1.state
        st_sw = SystemState(st.core, st.fast, st.wm, roll_store(st.epi, 1), st.prev_summary, st.has_prev)
        x2 = d["x"][:, cut:]
        o_own = system(x2, state=st, flags=probe_f, track_homeostasis=False)
        o_swp = system(x2, state=st_sw, flags=probe_f, track_homeostasis=False)
        o_les = system(x2, state=st, flags=off_f, track_homeostasis=False)
        tgt = d["targets"][:, 2 * n:]
        sel = d["mask"][:, 2 * n:] & (tgt >= 0)
        p_own, p_swp, p_les = (o.logits.argmax(-1) for o in (o_own, o_swp, o_les))
        donor_t = torch.full_like(tgt, -1)
        for i in range(m):
            for k in np.where(sub.mask[i, 2 * n:])[0]:
                donor_t[i, int(k)] = sub.info["mapping"][(i - 1) % m][int(sub.symbols[i, 2 * n + int(k)])]
        diff = sel & (donor_t != tgt)
        meta_at = torch.gather(o_own.state.epi.meta, 1, o_own.epi_index.clamp(min=0))
        cue = torch.as_tensor(sub.symbols[:, 2 * n:], dtype=torch.long)
        tot["pos"] += int(sel.sum())
        tot["own"] += int((p_own == tgt)[sel].sum()); tot["swp"] += int((p_swp == tgt)[sel].sum())
        tot["les"] += int((p_les == tgt)[sel].sum())
        tot["diff"] += int(diff.sum()); tot["follow"] += int((p_swp == donor_t)[diff].sum())
        tot["valid"] += int(o_own.epi_valid[sel].sum())
        tot["correct"] += int((o_own.epi_valid & (meta_at == cue))[sel].sum())
    system.train(was)
    pos = max(tot["pos"], 1)
    return {"own": tot["own"] / pos, "swapped_own": tot["swp"] / pos, "lesion": tot["les"] / pos,
            "donor_follow": (tot["follow"] / tot["diff"]) if tot["diff"] else float("nan"),
            "valid": tot["valid"] / pos, "correct": tot["correct"] / pos,
            "n_pos": tot["pos"], "n_diff": tot["diff"]}


DONOR_MARGIN = 0.20       # pre-registered: under the swap, donor-follow must exceed 1/n by this margin
RETR_VALID_MIN = 0.95     # pre-registered: retrieval must actually happen at >= 95% of probe cues
RETR_CORRECT_MIN = 0.80   # pre-registered: and hit the same-cue entry at >= 80% of probe cues


def episodic_validation_assessment(rows: List[Dict[str, float]]) -> Dict[str, object]:
    """Pure-Python judgement of the focused episodic-memory validation (one row per (n_pairs, seed)).
    SUPPORTED needs, for EVERY mapping-set size: ON > OFF and ON > lesion (pre-registered gains on every seed),
    the cross-episode swap to reduce accuracy and to be FOLLOWED (donor_follow >= 1/n + DONOR_MARGIN), and
    retrieval to be reliable.  ON <= OFF anywhere -> NOT REPLICATED.  Anything else -> INCONCLUSIVE (with reasons)."""
    lines, reasons, not_rep, all_ok = [], [], [], True
    sizes = sorted({int(r["n"]) for r in rows})
    for n in sizes:
        R = [r for r in rows if int(r["n"]) == n]
        col = lambda k, R=R: [r[k] for r in R]
        lines.append(f"-- n_pairs={n} ({len(R)} seeds, held-out MAPPINGS): chance (uniform over {n}) {1 / n:.3f} | "
                     f"prior-only baseline (train mappings -> test mappings) {_mean_std(col('prior'))}")
        for lab, k in (("ON  (episodic, trained+tested ON)", "on"), ("OFF (trained+tested OFF)", "off"),
                       ("ON-trained, memory lesioned at test", "lesion")):
            lines.append(f"   {lab:38s} {_mean_std(col(k))}")
        lines.append(f"   frozen-store probe protocol: own {_mean_std(col('own'))} | swapped store {_mean_std(col('swapped'))} "
                     f"| read off {_mean_std(col('lesion_probe'))}")
        lines.append(f"   donor-follow under swap {_mean_std(col('donor'))} (chance {1 / n:.2f}) | retrieval valid "
                     f"{_mean_std(col('valid'))} | same-cue hit {_mean_std(col('correct'))}")
        lines.append(f"   train loss (last 10) ON {_mean_std(col('loss_on'))} | OFF {_mean_std(col('loss_off'))}")
        v_rep = verdict([a - b for a, b in zip(col("on"), col("off"))], "ON beats OFF")
        v_les = verdict([a - b for a, b in zip(col("on"), col("lesion"))], "ON beats ON-lesioned")
        v_swp = verdict([a - b for a, b in zip(col("own"), col("swapped"))], "own store beats swapped store")
        donors = [x for x in col("donor") if x == x]
        donor_ok = bool(donors) and float(np.mean(donors)) >= 1 / n + DONOR_MARGIN
        retr_ok = float(np.mean(col("valid"))) >= RETR_VALID_MIN and float(np.mean(col("correct"))) >= RETR_CORRECT_MIN
        lines.append(f"   ON vs OFF: {v_rep.split(':')[0]} | ON vs lesion: {v_les.split(':')[0]} | own vs swapped: "
                     f"{v_swp.split(':')[0]} | donor-follow >= {1 / n + DONOR_MARGIN:.2f}: {donor_ok} | retrieval reliable: {retr_ok}")
        if v_rep.startswith("NOT SUPPORTED"):
            not_rep.append(n)
        ok = all(v.startswith("SUPPORTED") for v in (v_rep, v_les, v_swp)) and donor_ok and retr_ok
        if not ok:
            all_ok = False
            fails = [nm for nm, c in (("ON>OFF", v_rep.startswith("SUPPORTED")), ("ON>lesion", v_les.startswith("SUPPORTED")),
                                       ("own>swapped", v_swp.startswith("SUPPORTED")), ("donor-follow", donor_ok),
                                       ("retrieval reliable", retr_ok)) if not c]
            reasons.append(f"n_pairs={n}: failed {', '.join(fails)}")
    n_seeds = len({r["seed"] for r in rows})
    if not_rep:
        v = f"NOT REPLICATED: episodic ON did not beat OFF for n_pairs={not_rep} ({n_seeds} seeds)"
    elif all_ok:
        v = (f"SUPPORTED (indicative, {n_seeds} seeds per size; not a significance test): episodic ON beats OFF and the "
             f"lesion, the swapped store is followed, retrieval is reliable")
    else:
        v = "INCONCLUSIVE: " + "; ".join(reasons)
    return {"lines": lines, "verdict": v, "sizes": sizes}


def exp_episodic_validation(profile="validate") -> Dict[str, object]:
    """Focused question: does episodic memory give a reproducible, CAUSAL improvement on HELD-OUT MAPPINGS?
    Per (mapping-set size, seed): same init, same data-stream seed, same iterations and lr for ON and OFF."""
    P = PROFILES[profile] if isinstance(profile, str) else profile
    on = Flags(fast=False, wm=False, epi_read=True, epi_write=True)
    off = Flags(fast=False, wm=False, epi_read=False, epi_write=False)
    rows, t_start = [], time.time()
    for n in P.get("sizes", (2, 3)):
        for seed in P["seeds"]:
            t0 = time.time()
            sampler = lambda r, B, n=n: T.gen_pa(r, B, n, "train")
            test = T.gen_pa(np.random.RandomState(7000 + 100 * n + seed), P["eval_n"], n, "test")
            ref_train = T.gen_pa(np.random.RandomState(7500 + 100 * n + seed), 400, n, "train")
            T.assert_pa_disjoint(ref_train, test)                 # no shared mapping, correct labels, no shared sequence
            prior = T.ngram1_baseline(ref_train, test)["accuracy"]
            m_on, m_off = make_system(seed), make_system(seed)
            for (a, b) in zip(m_on.parameters(), m_off.parameters()):
                assert torch.equal(a, b), "ON/OFF models must start identical"
            l_on = _tail(train_loop(m_on, sampler, P["iters"], seed, flags=on))
            l_off = _tail(train_loop(m_off, sampler, P["iters"], seed, flags=off))
            r_on = evaluate(m_on, test, on)["acc"]
            r_off = evaluate(m_off, test, off)["acc"]
            r_les = evaluate(m_on, test, off)["acc"]
            c = pa_causal_eval(m_on, test, n)
            rows.append({"n": n, "seed": seed, "prior": prior, "on": r_on, "off": r_off, "lesion": r_les,
                         "own": c["own"], "swapped": c["swapped_own"], "lesion_probe": c["lesion"],
                         "donor": c["donor_follow"], "valid": c["valid"], "correct": c["correct"],
                         "n_pos": c["n_pos"], "n_diff": c["n_diff"], "loss_on": l_on, "loss_off": l_off})
            print(f"  n={n} seed {seed}: ON {r_on:.3f} OFF {r_off:.3f} lesion {r_les:.3f} | probe-protocol own {c['own']:.3f} "
                  f"swapped {c['swapped_own']:.3f} donor-follow {c['donor_follow']:.3f} | retrieval valid {c['valid']:.2f} "
                  f"same-cue {c['correct']:.2f} | prior {prior:.3f} ({time.time() - t0:.0f}s)", flush=True)
    res = episodic_validation_assessment(rows)
    res["rows"] = rows
    res["elapsed_s"] = time.time() - t_start
    return res


def run_validation(profile: str = "validate") -> Dict[str, object]:
    P = PROFILES[profile]
    print(f"\n=== FOCUSED EPISODIC-MEMORY VALIDATION (profile={profile}, seeds={P['seeds']}, iters={P['iters']}, "
          f"eval episodes={P['eval_n']}, mapping-set sizes={P.get('sizes', (2, 3))}) ===")
    print("Question: does episodic memory give a reproducible, causal improvement on HELD-OUT cue->value mappings?")
    print("A negative result is reported as such. Chance = uniform over the n values; the prior-only baseline is what a "
          "memory-less model trained on other mappings is expected to score.\n")
    r = exp_episodic_validation(profile)
    for ln in r["lines"]:
        print(ln)
    print("\nVERDICT:", r["verdict"])
    print(f"({r['elapsed_s']:.0f}s)")
    return r


def run_experiments(profile: str = "quick") -> Dict[str, Dict]:
    if profile == "validate":
        raise ValueError("profile 'validate' runs only the focused episodic validation: use run_validation('validate')")
    print(f"\n=== EXPERIMENTS (profile={profile}, seeds={PROFILES[profile]['seeds']}, iters={PROFILES[profile]['iters']}) ===")
    print("Experiments REPORT outcomes against baselines and controls; a negative result is not a test failure.\n")
    out = {}
    for name, fn in (("E1 temporal learning", exp_temporal), ("E2 fast plasticity", exp_fast),
                     ("E3 working memory", exp_wm), ("E4a episodic protocol", episodic_protocol),
                     ("E4b episodic in-task", exp_episodic), ("E5 replay / retention", exp_replay)):
        t0 = time.time()
        print(f"--- {name}")
        try:
            r = fn(profile) if name != "E4a episodic protocol" else fn(profile)
            for ln in r["lines"]:
                print("   ", ln)
            if "verdict" in r:
                print("    VERDICT:", r["verdict"])
            out[name] = r
        except Exception as e:                                       # noqa: BLE001
            print(f"    EXPERIMENT ERROR: {type(e).__name__}: {e}")
            traceback.print_exc()
        print(f"    ({time.time() - t0:.1f}s)")
    return out


# ========================================================================================
# TESTS
# ========================================================================================
def _sys(seed=0, dtype="float64", n=48, **kw) -> NIESystem:
    return make_system(seed, n_neurons=n, core_kw={"dtype": dtype, "seed": seed}, **kw)


def _pa_inputs(sys_: NIESystem, B=4, seed=0, split="train"):
    b = T.gen_pa(np.random.RandomState(seed), B, 3, split)
    return b, batch_to_torch(b, sys_.cfg)


def _raises(exc, fn) -> str:
    try:
        fn()
    except exc as e:
        return str(e)[:70]
    raise AssertionError(f"{exc.__name__} not raised")


def test_01_config_validation():
    core = make_core_config(0)
    bad = [dict(steps_per_symbol=0), dict(fast_decay=1.0), dict(fast_elig_decay=1.0), dict(fast_eta_init=0.0),
           dict(wm_units=0), dict(epi_capacity=0), dict(epi_topk=100), dict(epi_temperature=0.0)]
    for kw in bad:
        _raises(Batch2ConfigError, lambda kw=kw: Batch2Config(core=core, **kw).validate())
    _raises(Batch2ConfigError, lambda: Batch2Config(core=make_core_config(0, vocab=8), vocab=16).validate())
    msg = _raises(Batch2ConfigError, lambda: Batch2Config(core=make_core_config(0, readout_from="all")).validate())
    assert "readout_from" in msg, msg
    Batch2Config(core=make_core_config(0, readout_from="E")).validate()      # the supported setting passes
    return f"{len(bad) + 2} invalid configs rejected (incl. readout_from='all'); readout_from='E' accepted"


def test_02_construction_and_shapes():
    s = _sys(dtype="float32")
    b, d = _pa_inputs(s, B=3)
    out = s(d["x"], d["lengths"])
    S = d["x"].shape[1] // s.cfg.steps_per_symbol
    assert out.logits.shape == (3, S, s.cfg.vocab) and out.window_rates.shape == (3, S, s.core.NE)
    assert out.state.fast.delta.shape == (3, s.core.N, s.core.N) and out.state.wm.shape == (3, s.cfg.wm_units)
    assert out.state.epi.keys.shape == (3, s.cfg.epi_capacity, s.core.NE)
    groups = s.parameter_groups()
    assert set(groups) == {"input", "recurrent", "time_constants", "fast_meta", "wm", "head"}
    return f"logits {tuple(out.logits.shape)}, groups {sorted(groups)}"


def test_03_core_v1_equivalence():
    """With every Batch-2 mechanism off, the system reproduces Core v1 spikes/state exactly (float64)."""
    s = _sys()
    s.eval()
    b, d = _pa_inputs(s, B=3)
    off = Flags(False, False, False, False)
    o2 = s(d["x"], d["lengths"], flags=off, collect_spikes=True, track_homeostasis=False)
    o1 = s.core(d["x"], lengths=d["lengths"], return_activity=True, track_homeostasis=False)
    assert torch.equal(o1.activity.spikes_e, o2.spikes_e) and torch.equal(o1.activity.spikes_i, o2.spikes_i)
    assert torch.allclose(o1.rates, o2.core_rates, atol=1e-12)
    for k, v in o1.state.tensors().items():
        assert torch.allclose(v, o2.state.core.tensors()[k], atol=1e-12), k
    sps = s.cfg.steps_per_symbol
    ws = o1.activity.spikes_e.view(3, -1, sps, s.core.NE).sum(2) / sps
    assert torch.allclose(ws, o2.window_rates, atol=1e-12), "window summaries inconsistent with spikes"
    return "spikes, rates, final state and window summaries identical to NIECore.forward"


def test_04_fast_update_direction_bounds_decay():
    s = _sys()
    fp, core = s.fast, s.core
    N, NE = core.N, core.NE
    B = 2
    one = torch.ones(B, dtype=torch.float64)
    st = fp.init_state(B, "cpu", torch.float64)
    # a synapse that EXISTS (chosen dynamically) and an off-diagonal pair that does NOT
    syn = torch.nonzero(core.rec_mask)
    assert syn.shape[0] > 0, "connectivity mask is empty"
    post, pre = int(syn[0, 0]), int(syn[0, 1])
    assert float(core.rec_mask[post, pre]) > 0, "selected synapse must exist"
    absent = torch.nonzero((core.rec_mask == 0) & ~torch.eye(N, dtype=torch.bool))
    assert absent.shape[0] > 0, "need a non-existent synapse for the mask check"
    npost, npre = int(absent[0, 0]), int(absent[0, 1])
    assert float(core.rec_mask[npost, npre]) == 0

    def spikes(i_post, i_pre):
        zp = torch.zeros(B, N, dtype=torch.float64); zp[:, i_post] = 1.0
        zq = torch.zeros(B, N, dtype=torch.float64); zq[:, i_pre] = 1.0
        return zp, zq

    eta_pre = float(F.softplus(fp.raw_eta[0 if pre < NE else 1]))
    z_post, z_pre = spikes(post, pre)
    # (1) potentiation: one coincidence on the existing synapse -> exactly eta (first step: elig = z_pre = 1)
    st1 = fp.update(st, z_post, z_pre, one, core.rec_mask)
    d1 = float(min(eta_pre, fp.bound))
    assert d1 > 0
    assert torch.allclose(st1.delta[:, post, pre], torch.full((B,), d1, dtype=torch.float64)), "potentiation wrong"
    assert int((st1.delta != 0).sum()) == B, "only the (post, pre) synapse may change (once per batch element)"
    assert torch.allclose(st1.elig[:, pre], one) and float(st1.elig.sum()) == B, "eligibility trace wrong"
    # (2) a coincidence on a NON-existent synapse changes nothing
    zp2, zq2 = spikes(npost, npre)
    st_abs = fp.update(st, zp2, zq2, one, core.rec_mask)
    assert float(st_abs.delta.abs().sum()) == 0, "delta must stay zero off the connectivity mask"
    # (3) negative modulation depresses: from zero state ...
    st_neg = fp.update(st, z_post, z_pre, -one, core.rec_mask)
    assert torch.allclose(st_neg.delta[:, post, pre], torch.full((B,), -d1, dtype=torch.float64)), "depression wrong"
    # ... and from the potentiated state (elig is now lam_e*1 + 1)
    stn = fp.update(st1, z_post, z_pre, -one, core.rec_mask)
    expected = (fp.lam_f * d1 - eta_pre * (fp.lam_e + 1.0))
    expected = max(-fp.bound, min(fp.bound, expected))
    assert torch.allclose(stn.delta[:, post, pre], torch.full((B,), expected, dtype=torch.float64)), "depression from potentiated state wrong"
    assert float(stn.delta[0, post, pre]) < fp.lam_f * d1, "negative modulation must lower the weight change"
    # (4) zero modulation: pure decay, no new learning
    st0 = fp.update(st1, z_post, z_pre, 0 * one, core.rec_mask)
    assert torch.allclose(st0.delta, fp.lam_f * st1.delta), "modulation 0 must leave only decay"
    assert float(fp.update(st, z_post, z_pre, 0 * one, core.rec_mask).delta.abs().sum()) == 0
    # (5) bounds with a huge eta: potentiation saturates at +bound, depression at -bound, nothing off-mask
    with torch.no_grad():
        fp.raw_eta.fill_(8.0)
    ones_n = torch.ones(B, N, dtype=torch.float64)
    big, small = st, st
    for _ in range(200):
        big = fp.update(big, ones_n, ones_n, one, core.rec_mask)
        small = fp.update(small, ones_n, ones_n, -one, core.rec_mask)
    full_b = torch.full((B,), fp.bound, dtype=torch.float64)
    assert float(big.delta.abs().max()) <= fp.bound + 1e-12 and float(small.delta.abs().max()) <= fp.bound + 1e-12
    assert torch.allclose(big.delta[:, post, pre], full_b), "potentiation must saturate at +bound"
    assert torch.allclose(small.delta[:, post, pre], -full_b), "depression must saturate at -bound"
    assert float(big.delta[:, core.rec_mask == 0].abs().sum()) == 0, "bound test leaked off-mask"
    # (6) decay with no activity: exact per-step factor, then near zero
    zero = torch.zeros(B, N, dtype=torch.float64)
    one_step = fp.update(big, zero, zero, one, core.rec_mask)
    assert torch.allclose(one_step.delta, fp.lam_f * big.delta), "decay factor wrong"
    dec = big
    for _ in range(300):
        dec = fp.update(dec, zero, zero, one, core.rec_mask)
    assert float(dec.delta.abs().max()) < 0.01 * fp.bound, "delta did not decay"
    return (f"synapse ({post},{pre}) exists, ({npost},{npre}) does not; potentiation=eta, depression, "
            f"zero-modulation, +/-bound({fp.bound:.3f}) and decay verified")


def test_05_fast_dale_law():
    s = _sys()
    fp, core = s.fast, s.core
    M = F.softplus(core.w_rec_raw).clamp(max=core.w_cap).detach()
    Smat = core.rec_mask * core.rec_sign.unsqueeze(0)
    g = torch.Generator().manual_seed(0)
    for scale in (0.5, 5.0, 50.0):
        delta = (torch.rand(2, core.N, core.N, generator=g, dtype=torch.float64) * 2 - 1) * scale
        dW = fp.effective_delta_weight(M, Smat, delta)
        W_eff = M.unsqueeze(0) * Smat.unsqueeze(0) + dW
        assert (W_eff[:, :, : core.NE] >= -1e-12).all(), "excitatory column became negative"
        assert (W_eff[:, :, core.NE:] <= 1e-12).all(), "inhibitory column became positive"
        assert (W_eff[:, torch.arange(core.N), torch.arange(core.N)] == 0).all()
        assert (dW[:, core.rec_mask == 0] == 0).all(), "fast change leaked onto non-existent synapses"
    return "E columns >= 0 and I columns <= 0 for arbitrary delta (incl. |delta| >> weights)"


def test_06_fast_specificity_mechanism():
    """MECHANISM (not behaviour): after A->B experience, fast weights from A-neurons to B-neurons exceed
    those from an unrelated population C and those A->C, averaged over seeds."""
    ab, cb, ac = [], [], []
    for seed in range(4):
        s = _sys(seed, dtype="float64", n=64)
        s.eval()
        core, NE = s.core, s.core.NE
        syms = np.array([[0, 1, 2, 3, 0, 1, 2, 3, 0, 1]])
        x = encode_symbols(syms, s.cfg.vocab, s.cfg.steps_per_symbol, dtype=torch.float64)
        out = s(x, flags=Flags(True, False, False, False), track_homeostasis=False)
        d = out.state.fast.delta[0] * core.rec_mask
        win = core.w_in.detach()
        P = lambda k: [int(i) for i in torch.argsort(-win[:NE, k])[:12]]
        pA, pB, pC = P(0), P(1), P(2)

        def blk(post, pre):
            post = [p for p in post if p not in pre]
            sub = d[post][:, pre]
            cnt = core.rec_mask[post][:, pre].sum()
            return float(sub.sum() / cnt.clamp(min=1))
        ab.append(blk(pB, pA)); cb.append(blk(pB, pC)); ac.append(blk(pC, pA))
    assert np.mean(ab) > np.mean(cb), f"A->B {np.mean(ab):.4f} !> C->B {np.mean(cb):.4f}"
    assert np.mean(ab) > np.mean(ac), f"A->B {np.mean(ab):.4f} !> A->C {np.mean(ac):.4f}"
    return f"mean block potentiation A->B {np.mean(ab):.4f} > C->B {np.mean(cb):.4f}, A->C {np.mean(ac):.4f}"


def test_07_fast_state_reset_persistence_batch_specific():
    s = _sys()
    s.eval()
    b, d = _pa_inputs(s, B=2, seed=1)
    x = d["x"]
    sps = s.cfg.steps_per_symbol
    half = (x.shape[1] // (2 * sps)) * sps
    full = s(x, track_homeostasis=False)
    a = s(x[:, :half], track_homeostasis=False)
    c = s(x[:, half:], state=a.state, track_homeostasis=False)
    assert torch.allclose(full.state.fast.delta, c.state.fast.delta, atol=1e-10), "fast state not persisted across calls"
    assert torch.allclose(full.logits[:, -1], c.logits[:, -1], atol=1e-9)
    fresh = s(x[:, half:], track_homeostasis=False)
    assert not torch.allclose(fresh.state.fast.delta, c.state.fast.delta, atol=1e-8), "carried state had no effect"
    again = s.reset_episode(c.state)
    assert float(again.fast.delta.abs().sum()) == 0 and float(again.wm.abs().sum()) == 0
    assert torch.equal(again.epi.valid, c.state.epi.valid), "episodic store must survive an episode reset"
    x2 = torch.cat([x[:1], x[:1]], 0)
    o = s(x2, track_homeostasis=False)
    assert torch.allclose(o.state.fast.delta[0], o.state.fast.delta[1]), "identical streams must give identical fast state"
    o3 = s(torch.cat([x[:1], x[1:2]], 0), track_homeostasis=False)
    assert not torch.allclose(o3.state.fast.delta[0], o3.state.fast.delta[1]), "fast state must be batch/episode specific"
    return "carry == one long run; reset clears fast+WM but keeps the store; per-episode isolation"


def test_08_slow_fast_separation():
    s = _sys(dtype="float32")
    names = {id(p): n for n, p in s.named_parameters()}
    delta_like = [n for n in names.values() if "delta" in n or "elig" in n]
    assert not delta_like, "fast state must not be an nn.Parameter"
    b, d = _pa_inputs(s, B=3)
    before = {n: p.detach().clone() for n, p in s.named_parameters()}
    bufs = {n: v.clone() for n, v in s.named_buffers()}
    s.eval()
    out = s(d["x"], d["lengths"], flags=Flags(True, True, True, True), track_homeostasis=False)
    assert float(out.state.fast.delta.abs().sum()) > 0, "fast state should have changed during forward"
    for n, p in s.named_parameters():
        assert torch.equal(before[n], p.detach()), f"forward (fast plasticity) modified slow parameter {n}"
    for n, v in s.named_buffers():
        assert torch.equal(bufs[n], v), f"forward modified buffer {n} in eval/no-tracking mode"
    opt = torch.optim.Adam(trainable_parameters(s), lr=1e-2)
    s.train()
    o = s(d["x"], d["lengths"])
    masked_ce(o.logits, d["targets"], d["mask"]).backward()
    opt.step()
    assert not torch.equal(before["core.w_in"], s.core.w_in.detach()), "optimizer must change slow weights"
    fresh = s.new_state(3)
    assert float(fresh.fast.delta.abs().sum()) == 0, "new episode starts with zero fast state"
    assert all(not p.requires_grad for p in s.core.readout.parameters())
    return "fast state is not a parameter; forward never touches slow weights; optimizer never touches fast state"


def test_09_gradients():
    s = _sys(dtype="float32", n=64)
    s.train()
    b, d = _pa_inputs(s, B=6, seed=2)
    out = s(d["x"], d["lengths"])
    loss = masked_ce(out.logits, d["targets"], d["mask"])
    loss.backward()
    assert torch.isfinite(loss)
    report = []
    for g, ps in s.parameter_groups().items():
        for p in ps:
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"{g}: bad gradient"
        gn = float(sum(p.grad.norm() for p in ps))
        assert gn > 0, f"group '{g}' received zero gradient"
        report.append(f"{g}={gn:.1e}")
    assert float(s.fast.raw_eta.grad.norm()) > 0, "plasticity coefficient got no gradient"
    return "grad norms " + ", ".join(report)


def test_10_working_memory_unit():
    wm = GatedWorkingMemory(4, 3, gate_bias=-2.0).double()
    B = 2
    m = wm.init_state(B, "cpu", torch.float64)
    with torch.no_grad():
        wm.gate.weight.zero_(); wm.cand.weight.zero_(); wm.cand.bias.zero_()
        wm.gate.weight[:, 0] = 100.0                       # gate opens when feature 0 is on
        wm.gate.bias.fill_(-50.0)
        wm.cand.weight[:, 1] = 10.0                        # candidate carries feature 1
    f_write = torch.tensor([[1.0, 1.0, 0, 0]] * B, dtype=torch.float64)
    m, g = wm.step(f_write, m)
    assert float(g.min()) > 0.999 and float(m.min()) > 0.99, "write failed"
    stored = m.clone()
    f_idle = torch.zeros(B, 4, dtype=torch.float64)
    for _ in range(100):
        m, g = wm.step(f_idle, m)
    assert torch.allclose(m, stored, atol=1e-9), "gate-closed memory must be retained exactly"
    m2, _ = wm.step(torch.tensor([[1.0, -1.0, 0, 0]] * B, dtype=torch.float64), m)
    assert float(m2.max()) < -0.99, "overwrite with the gate open failed"
    return "write -> retained over 100 closed-gate steps -> overwritten when gate reopens"


def test_11_working_memory_system():
    s = _sys()
    s.eval()
    b, d = _pa_inputs(s, B=3)
    on = s(d["x"], d["lengths"], flags=Flags(False, True, False, False), track_homeostasis=False)
    off = s(d["x"], d["lengths"], flags=Flags(False, False, False, False), track_homeostasis=False)
    assert float(on.state.wm.abs().sum()) > 0 and float(off.state.wm.abs().sum()) == 0
    assert not torch.allclose(on.logits, off.logits), "lesioning WM must change the output"
    assert float(on.wm_gate.min()) > 0 and float(on.wm_gate.max()) < 1
    # lengths: state held at last valid step
    x = d["x"]
    sps = s.cfg.steps_per_symbol
    L = torch.tensor([x.shape[1]] * 2 + [x.shape[1] // 2])
    po = s(x, L, flags=Flags(False, True, False, False), track_homeostasis=False)
    solo = s(x[2:3, : x.shape[1] // 2], flags=Flags(False, True, False, False), track_homeostasis=False)
    assert torch.allclose(po.state.wm[2], solo.state.wm[0], atol=1e-9), "WM not held at the last valid step"
    return "WM changes outputs when lesioned; state held under padding"


def test_12_episodic_write_read_capacity():
    mem = EpisodicMemory(8, 5, capacity=4, topk=1)
    B = 2
    st = mem.init_store(B, "cpu", torch.float64)
    rd0 = mem.read(st, torch.randn(B, 8, dtype=torch.float64))
    assert not bool(rd0.valid.any()) and float(rd0.retrieved.abs().sum()) == 0 and (rd0.index == -1).all(), "empty store must be invalid"
    g = torch.Generator().manual_seed(0)
    K = torch.randn(10, B, 8, generator=g, dtype=torch.float64)
    V = torch.randn(10, B, 5, generator=g, dtype=torch.float64)
    for i in range(3):
        st = mem.write(st, K[i], V[i], meta=torch.tensor([i, i]))
    for i in range(3):
        rd = mem.read(st, K[i])
        assert bool(rd.valid.all()) and torch.allclose(rd.retrieved, V[i]) and (rd.score > 0.999).all()
        assert (st.meta[torch.arange(B), rd.index] == i).all()
    for i in range(3, 7):                                   # now exceed capacity 4: entries 0,1,2 evicted
        st = mem.write(st, K[i], V[i], meta=torch.tensor([i, i]))
    assert int(st.valid.sum(1).min()) == 4 and int(st.ptr[0]) == 7
    rd = mem.read(st, K[0])
    assert not bool((st.meta[torch.arange(B), rd.index] == 0).any()), "evicted episode still retrievable"
    rd = mem.read(st, K[6])
    assert (st.meta[torch.arange(B), rd.index] == 6).all()
    ages = sorted(st.age[0].tolist())
    assert ages == [3, 4, 5, 6], ages
    # write mask: only batch element 0 writes
    st2 = mem.init_store(B, "cpu", torch.float64)
    st2 = mem.write(st2, K[0], V[0], write_mask=torch.tensor([True, False]))
    assert int(st2.valid[0].sum()) == 1 and int(st2.valid[1].sum()) == 0
    # min_score gate
    mem_s = EpisodicMemory(8, 5, capacity=4, min_score=0.999)
    st3 = mem_s.write(mem_s.init_store(B, "cpu", torch.float64), K[0], V[0])
    assert bool(mem_s.read(st3, K[0]).valid.all()) and not bool(mem_s.read(st3, -K[0]).valid.any())
    info = mem.inspect(st, 0)
    assert info["n_valid"] == 4 and info["writes"] == 7
    return "empty-store validity, exact retrieval, FIFO eviction, write mask, min_score, inspection"


def test_13_episodic_meta_isolation_and_system():
    mem = EpisodicMemory(8, 5, capacity=4)
    g = torch.Generator().manual_seed(1)
    K = torch.randn(3, 1, 8, generator=g, dtype=torch.float64); V = torch.randn(3, 1, 5, generator=g, dtype=torch.float64)
    sa = sb = mem.init_store(1, "cpu", torch.float64)
    for i in range(3):
        sa = mem.write(sa, K[i], V[i], meta=torch.tensor([i]))
        sb = mem.write(sb, K[i], V[i], meta=torch.tensor([99 - i]))
    ra, rb = mem.read(sa, K[1]), mem.read(sb, K[1])
    assert torch.equal(ra.retrieved, rb.retrieved) and torch.equal(ra.index, rb.index), "read path depends on eval-only meta"
    s = _sys()
    s.eval()
    b, d = _pa_inputs(s, B=3)
    on = s(d["x"], d["lengths"], flags=Flags(False, False, True, True), track_homeostasis=False)
    off = s(d["x"], d["lengths"], flags=Flags(False, False, False, False), track_homeostasis=False)
    assert int(on.state.epi.valid.sum()) > 0 and int(off.state.epi.valid.sum()) == 0
    assert bool(on.epi_valid[:, 3:].any()), "probe windows should be able to retrieve study transitions"
    assert not torch.allclose(on.logits, off.logits)
    persist = s(d["x"], d["lengths"], state=s.reset_episode(on.state, keep_episodic=True),
                flags=Flags(False, False, True, False), track_homeostasis=False)
    assert bool(persist.epi_valid[:, 0].all()), "persisted store must be readable in the next episode"
    cleared = s.reset_episode(on.state, keep_episodic=False)
    assert int(cleared.epi.valid.sum()) == 0
    return "read path independent of meta; store persists across episode reset and clears on request"


def test_14_episodic_values_are_neural_not_labels():
    s = _sys()
    s.eval()
    b, d = _pa_inputs(s, B=2)
    out = s(d["x"], d["lengths"], flags=Flags(False, False, False, True), track_homeostasis=False)
    st = out.state.epi
    assert st.values.shape[-1] == s.core.NE and st.keys.shape[-1] == s.core.NE
    ok = st.values[st.valid]
    assert bool((ok >= 0).all()) and bool((ok <= 1).all()), "values must be spike-rate summaries in [0,1]"
    assert not st.values.requires_grad and not st.keys.requires_grad, "stored tensors must be detached"
    return "stored values are detached spike-rate summaries (no symbol ids / labels stored)"


def test_15_replay_integrity():
    buf = ReplayBuffer(capacity=10, policy="all", seed=0)
    rng = np.random.RandomState(0)
    train_b = T.gen_motif(rng, 40)
    test_b = T.gen_motif(np.random.RandomState(1), 40, heldout=True)
    buf.record(train_b)
    assert len(buf) == 10 and buf.seen == 40
    buf.assert_disjoint_from(test_b)
    _raises(AssertionError, lambda: buf.assert_disjoint_from(train_b))
    sm = buf.sample(np.random.RandomState(2), 6)
    assert sm.B == 6 and (sm.mask.sum() > 0)
    for b in range(sm.B):
        assert (sm.targets[b, : sm.lengths[b] - 1] == sm.symbols[b, 1: sm.lengths[b]]).all()
    hb = ReplayBuffer(capacity=5, policy="high_loss", frac=0.25)
    loss = np.arange(40, dtype=float)
    hb.record(train_b, loss)
    assert len(hb) == 5, f"capacity-5 buffer must hold exactly 5 items, holds {len(hb)}"
    kept = {i["hash"] for i in hb.items}
    top = {T.stable_hash(train_b.row(i)) for i in np.argsort(-loss)[:10]}
    assert kept <= top, "high_loss policy kept a low-loss sequence"
    _raises(ValueError, lambda: ReplayBuffer(capacity=0))
    _raises(ValueError, lambda: ReplayBuffer(5).sample(np.random.RandomState(0), 2))
    return "capacity/reservoir, disjointness check, causal targets, loss-based selection"


def test_16_consolidation_interface():
    s = _sys(dtype="float32")
    buf = ReplayBuffer(32)
    buf.record(T.gen_motif(np.random.RandomState(0), 16))
    # a POPULATED episodic store (plus fast/WM state) that consolidation must leave untouched
    _b0, d0 = _pa_inputs(s, B=2, seed=4)
    held = s(d0["x"], d0["lengths"], flags=Flags(False, True, True, True)).state
    assert int(held.epi.valid.sum()) > 0, "the store must be populated for this check to mean anything"
    store_before = held.epi.clone()
    wm_before = held.wm.detach().clone()
    cons = Consolidator(s, buf, lr=1e-2)
    w0 = s.core.w_in.detach().clone()
    info = cons.step(T.gen_pa(np.random.RandomState(1), 4, 3, "train"), np.random.RandomState(2), n_replay=4)
    assert "new" in info and "replay" in info and math.isfinite(info["replay"])
    assert not torch.equal(w0, s.core.w_in.detach()), "consolidation step must update slow weights"
    info2 = cons.step(None, np.random.RandomState(3), n_replay=4)
    assert "replay" in info2 and "new" not in info2
    for name in ("keys", "values", "valid", "age", "meta", "ptr"):
        assert torch.equal(getattr(store_before, name), getattr(held.epi, name)), f"consolidation altered store.{name}"
    assert torch.equal(wm_before, held.wm.detach()), "consolidation altered held working-memory state"
    return (f"replay-only and mixed steps update slow weights only; populated store "
            f"({int(held.epi.valid.sum())} entries) and WM state unchanged (replay loss {info['replay']:.3f})")


def test_17_variable_lengths_all_modules():
    s = _sys()
    s.eval()
    b, d = _pa_inputs(s, B=3, seed=3)
    x, sps = d["x"], s.cfg.steps_per_symbol
    n_short = x.shape[1] // sps - 3
    L = torch.tensor([x.shape[1], x.shape[1], n_short * sps])
    fl = Flags(True, True, True, True)
    po = s(x, L, flags=fl, track_homeostasis=False)
    solo = s(x[2:3, : n_short * sps], flags=fl, track_homeostasis=False)
    assert torch.allclose(po.logits[2, :n_short], solo.logits[0], atol=1e-8), "padded != solo (logits)"
    assert (po.logits[2, n_short:] == 0).all(), "padded windows must output zeros"
    assert torch.allclose(po.state.fast.delta[2], solo.state.fast.delta[0], atol=1e-9)
    assert torch.allclose(po.state.wm[2], solo.state.wm[0], atol=1e-9)
    assert torch.equal(po.state.epi.valid[2], solo.state.epi.valid[0])
    assert torch.allclose(po.state.epi.keys[2], solo.state.epi.keys[0], atol=1e-9)
    _raises(ValueError, lambda: s(x, torch.tensor([x.shape[1], x.shape[1], 5])))
    return "padded batch member equals its solo run (logits, fast, WM, episodic store)"


def test_18_numerical_stability():
    s = _sys(dtype="float32", n=64)
    s.eval()
    x = encode_symbols(np.random.RandomState(0).randint(0, 15, size=(2, 120)), s.cfg.vocab, s.cfg.steps_per_symbol)
    out = s(x, track_homeostasis=False)                           # T = 720 steps, all mechanisms on
    assert torch.isfinite(out.logits).all()
    assert out.stats["fast_max_abs"] <= s.fast.bound + 1e-6
    assert out.stats["clamp_fraction"] < 0.05, out.stats
    assert out.stats["max_abs_v"] < s.core.cfg.explode_limit
    _raises(NumericalInstabilityError, lambda: s(x * 1e7))
    bad = x.clone(); bad[0, 5, 2] = float("nan")
    _raises(NumericalInstabilityError, lambda: s(bad))
    return (f"720 steps finite; max|delta|={out.stats['fast_max_abs']:.3f} <= bound {s.fast.bound:.3f}; "
            f"max|v|={out.stats['max_abs_v']:.2f}; NaN/huge input raised")


def test_19_data_and_leakage_integrity():
    s = _sys()
    b = T.gen_motif(np.random.RandomState(0), 5)
    d = batch_to_torch(b, s.cfg)
    sps = s.cfg.steps_per_symbol
    oh = d["x"].view(5, -1, sps, s.cfg.vocab)
    for i in range(5):
        for p in range(int(b.lengths[i])):
            assert int(oh[i, p].sum(-1).min()) == 1 and int(oh[i, p, 0].argmax()) == int(b.symbols[i, p]), "input != current symbol"
        # the symbol that is the target of position p appears only at window p+1, never in window p
        for p in range(int(b.lengths[i]) - 1):
            if b.symbols[i, p] != b.targets[i, p]:
                assert float(oh[i, p, 0, int(b.targets[i, p])]) == 0.0, "target visible in its own prediction window"
    tr = T.gen_pa(np.random.RandomState(1), 100, 3, "train"); te = T.gen_pa(np.random.RandomState(2), 100, 3, "test")
    assert not (set(T.seq_hashes(tr)) & set(T.seq_hashes(te)))
    T.assert_pa_disjoint(tr, te)                         # mappings disjoint, labels correct, sequences disjoint
    return ("inputs contain only the current symbol; target absent from its prediction window; "
            "paired-associate train/test MAPPINGS and sequences disjoint")


def test_20_end_to_end_train_and_infer():
    s_on, s_off = _sys(1, "float32", 48), _sys(1, "float32", 48)
    for (a, b_) in zip(s_on.parameters(), s_off.parameters()):
        assert torch.equal(a, b_), "identical initial weights required"
    sampler = lambda r, B: T.gen_pa(r, B, 3, "train")
    w0 = s_on.core.w_in.detach().clone()
    h1 = train_loop(s_on, sampler, 25, data_seed=5, lr=1e-2, flags=Flags(True, True, True, True))
    h2 = train_loop(s_off, sampler, 25, data_seed=5, lr=1e-2, flags=Flags(False, False, False, False))
    assert all(math.isfinite(v) for v in h1["loss"] + h2["loss"])
    assert not torch.equal(w0, s_on.core.w_in.detach())
    f1, f2 = np.mean(h1["loss"][:5]), np.mean(h1["loss"][-5:])
    assert f2 < f1, f"training loss did not decrease with all mechanisms on: {f1:.3f} -> {f2:.3f}"
    te = T.gen_pa(np.random.RandomState(9), 24, 3, "test")
    m = evaluate(s_on, te, Flags(True, True, True, True))
    assert 0.0 <= m["acc"] <= 1.0 and math.isfinite(m["nll"]) and m["n"] == 72
    return (f"loss {f1:.3f} -> {f2:.3f} (all mechanisms on); inference acc {m['acc']:.3f} -- "
            "plumbing only, NOT a capability claim")


def test_21_device():
    s = _sys(dtype="float32")
    assert next(s.parameters()).device.type == "cpu"
    b, d = _pa_inputs(s, B=2)
    assert s(d["x"], d["lengths"]).logits.device.type == "cpu"
    if not torch.cuda.is_available():
        return "CPU OK; CUDA part NOT RUN: CUDA not available"
    g = _sys(dtype="float64").cuda()
    c = _sys(dtype="float64")
    g.load_state_dict(c.state_dict())
    dd = batch_to_torch(b, g.cfg, device="cuda")
    dc = batch_to_torch(b, c.cfg)
    og, oc = g(dd["x"], dd["lengths"]), c(dc["x"], dc["lengths"])
    assert og.logits.device.type == "cuda" and torch.allclose(og.logits.cpu(), oc.logits, atol=1e-5)
    return "CPU OK; CUDA forward matches CPU"


def test_22_core_v1_regression():
    """Run the complete, unmodified Core v1 suite (its CUDA sub-test may be NOT RUN -> reported as partial)."""
    fails, not_run = [], []
    for name, fn in _core_module.ALL_TESTS:
        try:
            d = fn()
            if isinstance(d, str) and d.startswith("NOT RUN"):
                not_run.append(name)
        except Exception as e:                                   # noqa: BLE001
            fails.append(f"{name}: {type(e).__name__}: {e}")
    assert not fails, "; ".join(fails)
    msg = f"{len(_core_module.ALL_TESTS)} Core v1 tests re-executed, 0 failures"
    if not_run:
        msg += f"; NOT RUN: {', '.join(not_run)}"
    return msg


def test_23_episodic_meta_per_window():
    """Evaluation-only metadata: each write carries the id of its KEY window; the model never reads it."""
    s = _sys()
    s.eval()
    b, d = _pa_inputs(s, B=3, seed=6)
    meta = torch.as_tensor(b.symbols, dtype=torch.long)
    S = meta.shape[1]
    fl = Flags(False, False, False, True)
    st = s(d["x"], d["lengths"], flags=fl, meta_ids=meta, track_homeostasis=False).state.epi
    for w in range(1, S):                                   # write at window w goes to ring slot w-1
        assert torch.equal(st.meta[:, w - 1], meta[:, w - 1]), f"write at window {w} must carry the key window's id"
    assert int(st.valid.sum(1).min()) == S - 1 and bool((st.meta[:, S - 1:] == -1).all())
    const = torch.tensor([5, 6, 7])
    st2 = s(d["x"], d["lengths"], flags=fl, meta_ids=const, track_homeostasis=False).state.epi
    assert bool((st2.meta[:, : S - 1] == const.unsqueeze(1)).all()), "(B,) ids must apply to every write"
    _raises(ValueError, lambda: s(d["x"], d["lengths"], meta_ids=torch.zeros(3, S + 1, dtype=torch.long)))
    fl2 = Flags(False, False, True, True)
    o3 = s(d["x"], d["lengths"], flags=fl2, meta_ids=meta, track_homeostasis=False)
    o4 = s(d["x"], d["lengths"], flags=fl2, meta_ids=meta + 100, track_homeostasis=False)
    assert torch.equal(o3.logits, o4.logits) and torch.equal(o3.epi_index, o4.epi_index), "model output depends on eval-only meta"
    return "write k carries key-window id; shape validation; logits and retrieval independent of meta"


def test_24_episode_and_batch_isolation():
    """An episode's outputs and memories do not depend on its batch partners or on earlier episodes."""
    s = _sys()
    s.eval()
    bt = T.gen_pa(np.random.RandomState(5), 3, 3, "train")
    assert not np.array_equal(bt.symbols[1], bt.symbols[2]), "partner episodes must differ for this test to mean anything"
    fl = Flags(True, True, True, True)

    def run(ids):
        d = batch_to_torch(bt.subset(ids), s.cfg)
        return s(d["x"], d["lengths"], flags=fl, track_homeostasis=False)

    a, c = run([0, 1]), run([0, 2])
    assert torch.allclose(a.logits[0], c.logits[0], atol=1e-9), "logits depend on batch partner"
    for nm in ("keys", "values"):
        assert torch.allclose(getattr(a.state.epi, nm)[0], getattr(c.state.epi, nm)[0], atol=1e-9), nm
    for nm in ("valid", "age", "meta", "ptr"):
        assert torch.equal(getattr(a.state.epi, nm)[0], getattr(c.state.epi, nm)[0]), nm
    assert torch.allclose(a.state.fast.delta[0], c.state.fast.delta[0], atol=1e-10)
    assert torch.allclose(a.state.wm[0], c.state.wm[0], atol=1e-10)
    assert not torch.allclose(a.logits[1], c.logits[1]), "the two partners must actually produce different outputs"
    d0 = batch_to_torch(bt.subset([0]), s.cfg)
    first = s(d0["x"], d0["lengths"], flags=fl, track_homeostasis=False)
    s(batch_to_torch(bt.subset([1]), s.cfg)["x"], flags=fl, track_homeostasis=False)       # an unrelated episode in between
    again = s(d0["x"], d0["lengths"], flags=fl, track_homeostasis=False)
    assert torch.equal(first.logits, again.logits) and torch.equal(first.state.epi.keys, again.state.epi.keys), \
        "a fresh episode was influenced by an earlier one"
    return "episode 0 identical with different batch partners and after an unrelated episode (logits, store, fast, WM)"


def test_25_store_swap_changes_retrieval():
    """The causal control is well-formed: swapping changes output only through the store; read-off ignores it."""
    s = _sys()
    s.eval()
    b, d = _pa_inputs(s, B=6, seed=7)
    n, sps = 3, s.cfg.steps_per_symbol
    cut = 2 * n * sps
    meta = torch.as_tensor(b.symbols, dtype=torch.long)
    o1 = s(d["x"][:, :cut], flags=Flags(False, False, True, True), meta_ids=meta[:, : 2 * n], track_homeostasis=False)
    st = o1.state
    assert int(st.epi.valid.sum()) > 0
    rolled = roll_store(st.epi, 1)
    for nm in ("keys", "values", "valid", "age", "meta", "ptr"):
        a_, r_ = getattr(st.epi, nm), getattr(rolled, nm)
        assert torch.equal(r_[1:], a_[:-1]) and torch.equal(r_[0], a_[-1]), f"roll_store wrong for {nm}"
    x2 = d["x"][:, cut:]
    probe, off = Flags(False, False, True, False), Flags(False, False, False, False)
    st_sw = SystemState(st.core, st.fast, st.wm, rolled, st.prev_summary, st.has_prev)
    own = s(x2, state=st, flags=probe, track_homeostasis=False)
    swp = s(x2, state=st_sw, flags=probe, track_homeostasis=False)
    assert not torch.allclose(own.logits, swp.logits), "swapping the store must change the output"
    assert torch.equal(own.state.epi.keys, st.epi.keys) and torch.equal(own.state.epi.ptr, st.epi.ptr), \
        "a read-only probe must not write to the store"
    l1 = s(x2, state=st, flags=off, track_homeostasis=False)
    l2 = s(x2, state=st_sw, flags=off, track_homeostasis=False)
    assert torch.equal(l1.logits, l2.logits), "with memory read off the store content must be irrelevant"
    return "roll_store correct; swap changes output; read-only probe leaves store intact; read-off ignores store"


def test_26_episodic_validation_assessment_logic():
    def row(n, seed, on=0.75, off=0.20, les=0.15, own=0.80, swp=0.10, donor=0.80, valid=1.0, correct=0.95):
        return dict(n=n, seed=seed, prior=0.06, on=on, off=off, lesion=les, own=own, swapped=swp, lesion_probe=0.15,
                    donor=donor, valid=valid, correct=correct, loss_on=0.4, loss_off=1.1)

    def run(**kw):
        return episodic_validation_assessment([row(n, sd, **kw) for n in (2, 3) for sd in range(5)])["verdict"]

    assert run().startswith("SUPPORTED"), run()
    assert run(on=0.21).startswith("NOT REPLICATED"), run(on=0.21)
    v = episodic_validation_assessment([row(n, sd, donor=1 / n) for n in (2, 3) for sd in range(5)])["verdict"]
    assert v.startswith("INCONCLUSIVE") and "donor-follow" in v, v
    v = run(correct=0.30)
    assert v.startswith("INCONCLUSIVE") and "retrieval reliable" in v, v
    v = run(swp=0.78)
    assert v.startswith("INCONCLUSIVE") and "own>swapped" in v, v
    v = run(les=0.74)
    assert v.startswith("INCONCLUSIVE") and "ON>lesion" in v, v
    mixed = [row(2, sd) for sd in range(5)] + [row(3, sd, on=0.2) for sd in range(5)]
    v = episodic_validation_assessment(mixed)["verdict"]
    assert v.startswith("NOT REPLICATED") and "[3]" in v, v
    return "SUPPORTED / NOT REPLICATED / INCONCLUSIVE (donor, retrieval, swap, lesion, mixed sizes) classified as designed"


def test_27_training_reproducible():
    sampler = lambda r, B: T.gen_pa(r, B, 3, "train")

    def run(data_seed):
        m = _sys(3, "float32", 48)
        train_loop(m, sampler, 3, data_seed=data_seed, batch_size=4, flags=Flags(False, False, True, True))
        return m

    a, b, c = run(11), run(11), run(12)
    for (n1, p1), (n2, p2) in zip(a.named_parameters(), b.named_parameters()):
        assert torch.equal(p1, p2), f"same seed and data stream gave different {n1}"
    for (n1, x1), (n2, x2) in zip(a.named_buffers(), b.named_buffers()):
        assert torch.equal(x1, x2), f"same seed and data stream gave different buffer {n1}"
    assert any(not torch.equal(p1, p3) for (_, p1), (_, p3) in zip(a.named_parameters(), c.named_parameters())), \
        "a different data stream must change the weights (otherwise the test is vacuous)"
    return "identical seed + data stream -> bit-identical parameters and buffers after 3 training steps; different stream differs"


def test_28_dtype_device_consistency():
    for dt in ("float32", "float64"):
        want = getattr(torch, dt)
        s = _sys(dtype=dt, n=32)
        b, d = _pa_inputs(s, B=2)
        out = s(d["x"], d["lengths"], flags=Flags(True, True, True, True))
        tensors = {**{f"core.{k}": v for k, v in out.state.core.tensors().items()},
                   "fast.delta": out.state.fast.delta, "fast.elig": out.state.fast.elig, "wm": out.state.wm,
                   "epi.keys": out.state.epi.keys, "epi.values": out.state.epi.values,
                   "prev_summary": out.state.prev_summary, "logits": out.logits, "window_rates": out.window_rates,
                   "wm_gate": out.wm_gate, "core_rates": out.core_rates, "epi_score": out.epi_score}
        for k, v in tensors.items():
            assert v.dtype == want and v.device.type == "cpu", f"{dt}: {k} is {v.dtype} on {v.device}"
        assert out.state.epi.valid.dtype == torch.bool and out.state.epi.age.dtype == torch.long
        assert out.state.has_prev.dtype == torch.bool and out.epi_index.dtype == torch.long
        other = d["x"].to(torch.float64 if dt == "float32" else torch.float32)
        assert s(other, d["lengths"]).logits.dtype == want, "input of the other dtype must be cast to the model dtype"
    return "float32 and float64 models keep every state/output tensor in the model dtype on CPU; other-dtype input is cast"


def test_29_validation_protocol_smoke():
    """The focused validation executes end to end on a tiny budget and its bookkeeping is consistent.
    This checks the PROTOCOL, not any scientific result."""
    tiny = {"seeds": [0], "iters": 3, "eval_n": 8, "sizes": (2,)}
    r = exp_episodic_validation(tiny)
    assert len(r["rows"]) == 1
    row = r["rows"][0]
    for k in ("on", "off", "lesion", "own", "swapped", "lesion_probe", "valid", "correct", "prior"):
        assert 0.0 <= row[k] <= 1.0, f"{k}={row[k]}"
    assert row["n_pos"] == 8 * 2, "every probe cue of every episode must be scored exactly once"
    assert row["valid"] >= 0.99, "retrieval must occur at the probe cues"
    assert r["verdict"].split(":")[0].split(" (")[0] in ("SUPPORTED", "NOT REPLICATED", "INCONCLUSIVE"), r["verdict"]
    return f"1 seed x n_pairs=2 x 3 iterations ran; n_pos={row['n_pos']}, retrieval valid {row['valid']:.2f} (protocol check only)"


ALL_TESTS_B2 = [
    ("01 config validation", test_01_config_validation),
    ("02 construction, shapes, parameter groups", test_02_construction_and_shapes),
    ("03 Core v1 equivalence (mechanisms off)", test_03_core_v1_equivalence),
    ("04 fast update direction/bound/decay/mod", test_04_fast_update_direction_bounds_decay),
    ("05 Dale's law under fast plasticity", test_05_fast_dale_law),
    ("06 fast plasticity specificity (mechanism)", test_06_fast_specificity_mechanism),
    ("07 fast reset/persistence/batch-specific", test_07_fast_state_reset_persistence_batch_specific),
    ("08 slow/fast pathway separation", test_08_slow_fast_separation),
    ("09 gradients (all groups, eta)", test_09_gradients),
    ("10 working memory unit", test_10_working_memory_unit),
    ("11 working memory in system", test_11_working_memory_system),
    ("12 episodic write/read/capacity", test_12_episodic_write_read_capacity),
    ("13 episodic isolation & persistence", test_13_episodic_meta_isolation_and_system),
    ("14 episodic stores neural values only", test_14_episodic_values_are_neural_not_labels),
    ("15 replay integrity", test_15_replay_integrity),
    ("16 consolidation interface", test_16_consolidation_interface),
    ("17 variable lengths, all modules", test_17_variable_lengths_all_modules),
    ("18 numerical stability", test_18_numerical_stability),
    ("19 data / leakage integrity", test_19_data_and_leakage_integrity),
    ("20 end-to-end train + infer", test_20_end_to_end_train_and_infer),
    ("21 device (CPU / CUDA)", test_21_device),
    ("22 Core v1 regression suite", test_22_core_v1_regression),
    ("23 episodic eval-only meta per window", test_23_episodic_meta_per_window),
    ("24 episode / batch isolation", test_24_episode_and_batch_isolation),
    ("25 store swap control well-formed", test_25_store_swap_changes_retrieval),
    ("26 validation verdict logic", test_26_episodic_validation_assessment_logic),
    ("27 training reproducibility", test_27_training_reproducible),
    ("28 dtype / device consistency", test_28_dtype_device_consistency),
    ("29 validation protocol smoke", test_29_validation_protocol_smoke),
]


def run_tests() -> bool:
    print(f"torch {torch.__version__} | CUDA: {torch.cuda.is_available()}\n=== NIE BATCH 2 TESTS ===")
    n_pass = n_partial = n_fail = 0
    for name, fn in ALL_TESTS_B2:
        t0 = time.time()
        try:
            detail = fn() or ""
            status = "PARTIAL" if "NOT RUN" in detail else "PASS"      # a sub-check was NOT RUN: not a full pass
        except Exception as e:                                   # noqa: BLE001
            status = "FAIL"
            tb = traceback.extract_tb(e.__traceback__)[-1]
            detail = f"{type(e).__name__}: {e} (line {tb.lineno})"
        n_pass += status == "PASS"; n_partial += status == "PARTIAL"; n_fail += status == "FAIL"
        print(f"[{status:7s}] {name:44s} {time.time() - t0:6.1f}s  {detail}")
    print(f"\nSUMMARY: {n_pass} passed, {n_partial} partial (some sub-check NOT RUN), {n_fail} failed "
          f"of {len(ALL_TESTS_B2)}")
    return n_fail == 0


def main(profile: str = "quick", experiments: bool = True, tests: bool = True) -> None:
    """profile 'quick' / 'standard': tests + experiments E1-E5.  profile 'validate': tests + ONLY the focused
    episodic-memory validation (set tests=False to skip the unit tests as well)."""
    print(f"torch {torch.__version__} | CUDA available: {torch.cuda.is_available()} "
          f"(experiments run on CPU; CUDA is exercised only by test 21 when present)")
    print("--- task/data self-tests (NumPy) ---")
    T.run_task_tests()
    ok = run_tests() if tests else True      # True when nothing FAILED; partial results are NOT full passes
    if not tests:
        print("(unit tests skipped by request)")
    if experiments:
        if profile == "validate":
            run_validation(profile)
        else:
            run_experiments(profile)
    if not ok:
        print("\nSome tests FAILED -- experiment results above are not trustworthy until they pass.")




# ---- run ---------------------------------------------------------------------------
PROFILE = "quick"        # "quick" (1 seed, tiny budgets) | "standard" (3 seeds, all experiments) | "validate" (focused episodic validation only)
RUN_TESTS = True         # False skips the unit tests (e.g. when repeating a "validate" run)
if __name__ == "__main__":
    main(PROFILE, tests=RUN_TESTS)
