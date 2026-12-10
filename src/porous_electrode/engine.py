"""Core electrochemical engine: port-current decomposition and time march.

Port current conservation per control volume gives the decomposition

    j_app(t) = j_f(eta, c) + j_c(t),   j_c = Cdl_vol * d eta / dt

so the double-layer (capacitive) share follows directly once the
Butler-Volmer Faradaic share is evaluated. Charge accounting uses int64
nanocoulomb fixed-point counters so cumulative historical charge can never
drift (or regress on replica fail-over) through floating-point summation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict

import numpy as np

from .parameters import FARADAY, R_GAS, ElectrodeParams, ElectrodeState
from .solver import solve_tridiag
from .waveform import Waveform

# fixed-point scale for durable charge counters: 1 count = 1 nC
NANOCOULOMB = 1_000_000_000
# argument clamp for sinh/exp to stay within float64 range
BV_ARG_LIMIT = 500.0


@dataclass
class StepReport:
    """Result of one :meth:`Engine.advance` request."""

    t_start: float
    t_end: float
    n_substeps: int

    i_port: float          # mean port current [A] (signed, + = charge)
    i_faradaic: float      # mean Faradaic current [A]
    i_capacitive: float    # mean double-layer current [A]

    q_port_nc: int         # integrated charges, nanocoulomb counters
    q_faradaic_nc: int
    q_capacitive_nc: int

    e_dl: float            # double-layer stored energy at t_end [J]
    e_dl_delta: float      # change over the step [J]

    eta_mean: float
    eta_max: float
    ce_min: float
    ce_max: float
    theta_min: float
    theta_max: float

    @property
    def faradaic_fraction(self) -> float:
        if self.i_port == 0.0:
            return 0.0
        return self.i_faradaic / self.i_port

    @property
    def capacitive_fraction(self) -> float:
        if self.i_port == 0.0:
            return 0.0
        return self.i_capacitive / self.i_port

    def to_dict(self) -> Dict[str, float]:
        return {
            "t_start": self.t_start,
            "t_end": self.t_end,
            "n_substeps": self.n_substeps,
            "i_port": self.i_port,
            "i_faradaic": self.i_faradaic,
            "i_capacitive": self.i_capacitive,
            "faradaic_fraction": self.faradaic_fraction,
            "capacitive_fraction": self.capacitive_fraction,
            "q_port_nc": self.q_port_nc,
            "q_faradaic_nc": self.q_faradaic_nc,
            "q_capacitive_nc": self.q_capacitive_nc,
            "e_dl": self.e_dl,
            "e_dl_delta": self.e_dl_delta,
            "eta_mean": self.eta_mean,
            "eta_max": self.eta_max,
            "ce_min": self.ce_min,
            "ce_max": self.ce_max,
            "theta_min": self.theta_min,
            "theta_max": self.theta_max,
        }


class Engine:
    """Stateful porous-electrode simulation engine."""

    def __init__(self, params: ElectrodeParams,
                 state: ElectrodeState | None = None,
                 time_s: float = 0.0):
        self.p = params
        self.state = state if state is not None else params.initial_state()
        if self.state.n_cv != params.n_cv:
            raise ValueError("state/params control-volume count mismatch")
        self.t = float(time_s)

        # durable monotonic counters (int64 nanocoulombs, signed)
        self.q_port_nc = 0
        self.q_faradaic_nc = 0
        self.q_capacitive_nc = 0
        # cycle bookkeeping (persisted)
        self.half_cycles = 0
        self.full_cycles = 0
        self._last_sign = 0          # sign of last non-deadband current

        # scratch arrays reused across requests to bound memory
        n = params.n_cv
        self._j0 = np.empty(n)
        self._jf = np.empty(n)
        self._src_acc = np.zeros(n)

    # ------------------------------------------------------------------ #
    # kinetics
    # ------------------------------------------------------------------ #
    def exchange_current_into(self, state: ElectrodeState,
                              out: np.ndarray) -> np.ndarray:
        """j0 = F k0 sqrt(c_e * c_s_max theta * c_s_max (1-theta)).

        Concentration gating: depleted reactants drive j0 -> 0, so the
        Faradaic reaction shuts off rather than going singular.
        """
        p = self.p
        if p.k0 == 0.0:
            out.fill(0.0)
            return out
        theta = np.clip(state.theta, p.theta_eps, 1.0 - p.theta_eps)
        ce = np.maximum(state.ce, p.ce_floor)
        cs = p.c_s_max
        inside = ce * (cs * theta) * (cs * (1.0 - theta))
        np.multiply(FARADAY * p.k0, np.sqrt(np.maximum(inside, 0.0)),
                    out=out)
        return out

    def faradaic_current_into(self, state: ElectrodeState,
                              j0: np.ndarray, out: np.ndarray) -> np.ndarray:
        """Symmetric Butler-Volmer volumetric current [A/m^3].

        Beyond the stoichiometry safety clamps the corresponding reaction
        direction is physically impossible (no vacant sites / no lithium),
        so it is gated to zero. Without this one-sided gate a clamped theta
        could no longer absorb the solid-phase source while the electrolyte
        source kept accumulating, which would blow the concentration field
        up under sustained polarization.
        """
        if self.p.k0 == 0.0:
            out.fill(0.0)
            return out
        arg = FARADAY * state.eta / (2.0 * R_GAS * self.p.temperature)
        np.clip(arg, -BV_ARG_LIMIT, BV_ARG_LIMIT, out=arg)
        np.multiply(2.0 * j0, np.sinh(arg), out=out)
        eps = self.p.theta_eps
        # Sign convention: j_f > 0 lithiates (theta rises, needs vacant
        # sites theta < 1); j_f < 0 delithiates (theta falls, needs Li).
        # Shut off the impossible direction at each stoichiometry clamp.
        can_lithiate = (state.theta < 1.0 - eps)
        can_delithiate = (state.theta > eps)
        out = np.where((out > 0.0) & ~can_lithiate, 0.0, out)
        out = np.where((out < 0.0) & ~can_delithiate, 0.0, out)
        return out

    # ------------------------------------------------------------------ #
    # time march
    # ------------------------------------------------------------------ #
    def _stable_dt(self, jf: np.ndarray) -> float:
        """Explicit stability limit covering both relaxations.

        1. Double-layer RC: linearized BV conductance j0*F/(RT) gives
           tau_eta = Cdl / (j0 F/RT).
        2. Solid storage: a single step must not move theta by more than a
           small fraction of its available range, otherwise explicit Euler
           overshoots the depletion clamp and the source signs flip.
        With no active reaction the RC scale is infinite and edge clipping
        / the request horizon bound the step alone.
        """
        p = self.p
        conductance = self._j0 * FARADAY / (R_GAS * p.temperature)
        g_max = float(np.max(conductance))
        candidates = []
        if g_max > 0.0:
            candidates.append(p.safety * p.cap_vol / g_max)
        jf_max = float(np.max(np.abs(jf)))
        if jf_max > 0.0:
            # keep d(theta) <= safety per step
            candidates.append(
                p.safety * FARADAY * p.c_s_max / jf_max)
        if not candidates:
            return math.inf
        return max(min(candidates), p.min_dt)

    def advance(self, waveform: Waveform, horizon: float) -> StepReport:
        """Advance from ``self.t`` for ``horizon`` seconds.

        Substeps are clipped to pulse edges (never crossing one) and to the
        explicit double-layer stability limit. Electrolyte diffusion is
        applied once per request with an implicit zero-flux finite-volume
        scheme using the time-averaged Faradaic source.
        """
        p = self.p
        st = self.state
        if not math.isfinite(horizon) or horizon < 0.0:
            raise ValueError(f"horizon must be a finite non-negative number, "
                             f"got {horizon}")
        t_end = self.t + horizon
        if t_end > waveform.t_end + 1e-12:
            raise ValueError(
                f"horizon reaches t={t_end} beyond waveform end "
                f"{waveform.t_end}")
        # fail fast on a corrupted state before any mutation, so a NaN/Inf can
        # never propagate into the integer charge counters or half-apply
        for name, arr in (("eta", st.eta), ("theta", st.theta),
                          ("ce", st.ce)):
            if not np.all(np.isfinite(arr)):
                raise FloatingPointError(
                    f"engine state field {name} is not finite; refusing to "
                    f"advance from a corrupt state")

        t0 = self.t
        e_dl0 = self._double_layer_energy(st)
        dt_sum = 0.0
        n_sub = 0
        self._src_acc.fill(0.0)
        acc_port = 0.0
        acc_f = 0.0
        acc_c = 0.0
        acc_eta = 0.0

        while self.t < t_end - 1e-15:
            j_app_demand = waveform.current_at(self.t)
            self.exchange_current_into(st, self._j0)
            self.faradaic_current_into(st, self._j0, self._jf)
            jf = self._jf
            # one-sided gate on the PRE-step stoichiometry: a CV pinned at
            # the upper clamp (no vacant sites) cannot lithiate, and one at
            # the lower clamp (no Li left) cannot delithiate
            eps = p.theta_eps
            jf = np.where(st.theta >= 1.0 - eps, np.minimum(jf, 0.0), jf)
            jf = np.where(st.theta <= eps, np.maximum(jf, 0.0), jf)

            # cutoff-voltage current limiting: a CV already at its eta
            # cutoff cannot accept more current in that direction, so clip
            # the applied current to what the double layer + reaction can
            # physically take. This keeps eta bounded at full saturation.
            j_app = np.full_like(jf, j_app_demand)
            eta_hi = p.eta_cutoff
            j_app = np.where((st.eta >= eta_hi) & (jf < j_app_demand),
                             jf, j_app)
            j_app = np.where((st.eta <= -eta_hi) & (jf > j_app_demand),
                             jf, j_app)

            dt_stab = self._stable_dt(jf)
            dt_edge = waveform.clipped_step(
                self.t, t_end - self.t)
            dt = min(dt_stab, dt_edge)
            if not math.isfinite(dt) or dt <= 0.0:
                dt = max(dt_edge, p.min_dt)
            dt = max(dt, p.min_dt)
            if n_sub >= p.max_substeps:
                raise RuntimeError(
                    f"substep limit {p.max_substeps} exceeded; reduce horizon")

            # ---- double layer: Cdl d eta/dt = j_app - j_f (explicit) ----
            jc = j_app - jf
            st.eta += dt * jc / p.cap_vol
            np.clip(st.eta, -eta_hi, eta_hi, out=st.eta)

            # ---- solid storage: j_f > 0 is lithiation (Li enters the
            #      solid), so c_s_max dtheta/dt = +j_f/F and theta rises ----
            st.theta += dt * jf / (FARADAY * p.c_s_max)
            np.clip(st.theta, p.theta_eps, 1.0 - p.theta_eps, out=st.theta)

            # electrolyte salt balance: lithiation consumes Li+ from the
            # electrolyte. With the migration (transference) correction the
            # salt source is -(1-t+) j_f/F; accumulated for the single
            # implicit solve per request
            self._src_acc -= dt * (1.0 - p.transference) * jf / FARADAY

            acc_port += float(np.mean(j_app)) * dt
            acc_f += float(np.mean(jf)) * dt
            acc_c += float(np.mean(jc)) * dt
            acc_eta += float(np.mean(st.eta)) * dt
            dt_sum += dt
            n_sub += 1
            self.t += dt

        if dt_sum <= 0.0:
            raise RuntimeError("zero effective integration time")

        self._implicit_electrolyte(dt_sum)

        vol = p.volume
        i_port = acc_port * vol / dt_sum
        i_f = acc_f * vol / dt_sum
        i_c = acc_c * vol / dt_sum
        e_dl1 = self._double_layer_energy(st)

        # Integer charge accounting. Port and Faradaic charge are each
        # rounded to the nanocoulomb fixed-point grid; the capacitive
        # counter is DERIVED by integer subtraction. This enforces the
        # conservation identity q_port == q_f + q_c exactly at the counter
        # level, which independent rounding of all three would violate
        # (~25% of cases would be off by one nanocoulomb).
        qp = to_nanocoulombs(i_port * dt_sum)
        qf = to_nanocoulombs(i_f * dt_sum)
        qc = qp - qf
        self.q_port_nc += qp
        self.q_faradaic_nc += qf
        self.q_capacitive_nc += qc
        self._update_cycles(i_port)

        return StepReport(
            t_start=t0, t_end=self.t, n_substeps=n_sub,
            i_port=i_port, i_faradaic=i_f, i_capacitive=i_c,
            q_port_nc=qp, q_faradaic_nc=qf, q_capacitive_nc=qc,
            e_dl=e_dl1, e_dl_delta=e_dl1 - e_dl0,
            eta_mean=acc_eta / dt_sum, eta_max=float(np.max(np.abs(st.eta))),
            ce_min=float(np.min(st.ce)), ce_max=float(np.max(st.ce)),
            theta_min=float(np.min(st.theta)),
            theta_max=float(np.max(st.theta)),
        )

    def _implicit_electrolyte(self, dt: float) -> None:
        """c^{n+1} - r L c^{n+1} = c^n + dt * mean_source, zero flux ends.

        L is the 1-D finite-volume Laplacian with Neumann (zero-flux) rows,
        which conserves total salt exactly. Solved by cyclic reduction.
        """
        p = self.p
        n = p.n_cv
        r = p.diff_e * dt / (p.dx * p.dx)
        a = np.full(n, -r)
        c = np.full(n, -r)
        b = np.full(n, 1.0 + 2.0 * r)
        # Neumann (zero-flux) boundary rows drop the outward off-diagonal.
        a[0] = 0.0
        b[0] = 1.0 + r
        c[-1] = 0.0
        if n > 1:
            b[-1] = 1.0 + r
        else:
            # A single CV is both boundaries at once and has no neighbour, so
            # neither off-diagonal exists: the row is the identity, i.e. with
            # zero source ce' = ce exactly (no spurious salt loss).
            b[0] = 1.0
        mean_src = self._src_acc / dt
        rhs = self.state.ce + dt * mean_src
        new_ce = solve_tridiag(a, b, c, rhs)
        # Last-resort positivity guard. The implicit M-matrix only yields a
        # negative entry when the RHS source itself drains a CV below zero
        # (extreme sustained reaction); flooring here trades strict local
        # conservation for a finite, non-NaN state and the concentration
        # gating then shuts the reaction off so no further source is added.
        new_ce = np.maximum(new_ce, p.ce_floor)
        self.state.ce = new_ce

    def _double_layer_energy(self, st: ElectrodeState) -> float:
        """E_dl = 1/2 Cdl_vol V mean(eta^2) [J]."""
        return float(0.5 * self.p.cap_vol * self.p.volume
                     * np.mean(st.eta * st.eta))

    def _update_cycles(self, mean_i: float) -> None:
        """Half/full cycle counting with dead band and hysteresis.

        ``mean_i`` is the mean port current in amperes. A half cycle is a
        sign reversal outside the dead band; two half cycles make one full
        cycle. Open-circuit intervals preserve the previous direction, so
        relaxation does not fabricate cycles.
        """
        if abs(mean_i) < self.p.cycle_deadband:
            return
        sign = 1 if mean_i > 0 else -1
        if self._last_sign == 0:
            self._last_sign = sign
            return
        if sign != self._last_sign:
            self.half_cycles += 1
            self._last_sign = sign
            if self.half_cycles % 2 == 0:
                self.full_cycles += 1

    # ------------------------------------------------------------------ #
    # snapshots for persistence
    # ------------------------------------------------------------------ #
    def snapshot(self) -> Dict[str, np.ndarray | int | float]:
        return {
            "time_s": self.t,
            "eta": self.state.eta.copy(),
            "theta": self.state.theta.copy(),
            "ce": self.state.ce.copy(),
            "q_port_nc": int(self.q_port_nc),
            "q_faradaic_nc": int(self.q_faradaic_nc),
            "q_capacitive_nc": int(self.q_capacitive_nc),
            "half_cycles": int(self.half_cycles),
            "full_cycles": int(self.full_cycles),
            "last_sign": int(self._last_sign),
        }

    def restore(self, snap: Dict[str, np.ndarray | int | float]) -> None:
        n = self.p.n_cv
        eta = np.asarray(snap["eta"], dtype=np.float64)
        theta = np.asarray(snap["theta"], dtype=np.float64)
        ce = np.asarray(snap["ce"], dtype=np.float64)
        if eta.shape != (n,) or theta.shape != (n,) or ce.shape != (n,):
            raise ValueError("snapshot control-volume count mismatch")
        # reject corrupt/non-finite state eagerly rather than letting NaN
        # propagate into the integer charge counters on the next advance
        for name, arr in (("eta", eta), ("theta", theta), ("ce", ce)):
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"snapshot field {name} contains non-finite")
        qp = int(snap["q_port_nc"])
        qf = int(snap["q_faradaic_nc"])
        qc = int(snap["q_capacitive_nc"])
        if qp != qf + qc:
            raise ValueError(
                "snapshot violates charge identity q_port != q_f + q_c")
        self.state = ElectrodeState(eta, theta, ce)
        self.t = float(snap["time_s"])
        self.q_port_nc = qp
        self.q_faradaic_nc = qf
        self.q_capacitive_nc = qc
        self.half_cycles = int(snap["half_cycles"])
        self.full_cycles = int(snap["full_cycles"])
        self._last_sign = int(snap["last_sign"])

    def memory_bytes(self) -> int:
        """Total long-lived engine memory in bytes."""
        arrays = [self.state.eta, self.state.theta, self.state.ce,
                  self._j0, self._jf, self._src_acc]
        return int(sum(a.nbytes for a in arrays))


def to_nanocoulombs(coulombs: float) -> int:
    """Signed coulombs -> integer nanocoulombs (round half away from zero)."""
    scaled = coulombs * NANOCOULOMB
    if scaled >= 0.0:
        return int(math.floor(scaled + 0.5))
    return int(math.ceil(scaled - 0.5))
