"""Physical parameters and initial conditions for the homogenized porous
electrode model.

Model (per finite control volume, SI units):
  * double-layer overpotential       eta        [V]
  * solid surface stoichiometry      theta_s    [-], 0 < theta < 1
  * electrolyte salt concentration   c_e        [mol/m^3]

Governing equations (volumetric). Sign convention: j_f > 0 is lithiation
(Li+ enters the solid, theta rises, electrolyte salt is consumed):
  Cdl * d eta/dt = j_app - j_f                          (double layer)
  c_s_max * d theta_s/dt = j_f / F                      (solid storage)
  dc_e/dt = D_e * d2c_e/dx2 - (1 - t_plus) * j_f / F    (electrolyte)

with symmetric Butler-Volmer kinetics
  j_f = j0 * 2 sinh(F eta / (2 R T))
  j0  = F k0 * sqrt( c_e * c_s_max * theta_s
                     * c_s_max * (1 - theta_s) )
which gates the reaction to zero as reactants deplete.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

FARADAY = 96485.33212          # C/mol
R_GAS = 8.314462618            # J/(mol K)


@dataclass(frozen=True)
class ElectrodeParams:
    """Geometry, transport and kinetic parameters for one electrode."""

    n_cv: int = 200_000                 # number of finite control volumes
    length: float = 80e-6               # electrode thickness [m]
    area: float = 1.0                   # planar electrode area [m^2]

    cdl: float = 0.2                    # double-layer capacitance [F/m^2]
    specific_area: float = 1.5e6        # active area per electrode volume [1/m]

    c_s_max: float = 28700.0            # max solid Li concentration [mol/m^3]
    theta0: float = 0.45                # initial uniform stoichiometry [-]
    ce0: float = 1000.0                 # initial electrolyte concentration

    k0: float = 1e-8                    # BV rate constant [m/s]
    diff_e: float = 3.5e-10             # electrolyte diffusivity [m^2/s]
    transference: float = 0.35          # Li+ transference number t_+ [-]
    temperature: float = 298.15         # [K]

    # cutoff overpotential [V]: beyond this the cell can no longer accept
    # current in that direction (analogous to upper/lower cutoff voltage),
    # so the applied current is clipped rather than driving eta unbounded.
    eta_cutoff: float = 0.5

    # stoichiometry / concentration safety clamps (depletion guard)
    theta_eps: float = 1e-6
    ce_floor: float = 1.0e-3

    # numerical controls
    safety: float = 0.2                 # explicit-step safety factor
    max_substeps: int = 20000
    min_dt: float = 1.0e-9
    # applied-current dead band for cycle counting [A]
    cycle_deadband: float = 1.0e-9

    @property
    def dx(self) -> float:
        return self.length / self.n_cv

    @property
    def volume(self) -> float:
        return self.length * self.area

    @property
    def cap_vol(self) -> float:
        """Volumetric double-layer capacitance [F/m^3]."""
        return self.cdl * self.specific_area

    def initial_state(self) -> "ElectrodeState":
        n = self.n_cv
        return ElectrodeState(
            eta=np.zeros(n, dtype=np.float64),
            theta=np.full(n, self.theta0, dtype=np.float64),
            ce=np.full(n, self.ce0, dtype=np.float64),
        )


@dataclass
class ElectrodeState:
    """Per-CV state vectors (all length n_cv, float64)."""

    eta: np.ndarray
    theta: np.ndarray
    ce: np.ndarray

    @property
    def n_cv(self) -> int:
        return self.eta.shape[0]

    def copy(self) -> "ElectrodeState":
        return ElectrodeState(self.eta.copy(), self.theta.copy(),
                              self.ce.copy())

    def memory_bytes(self) -> int:
        return int(sum(a.nbytes for a in (self.eta, self.theta, self.ce)))
