"""End-to-end demonstration: current split under diverse charging profiles.

Shows the capacitive/Faradaic decomposition evolving over time for a pulse
train, a square-wave reversal, and an open-circuit relaxation — the kind of
output a charging-strategy selector consumes.

Run:
    PYTHONPATH=src python -m benchmarks.demo_split
"""

import numpy as np

from porous_electrode.engine import Engine
from porous_electrode.parameters import ElectrodeParams
from porous_electrode.waveform import Waveform, Segment, square_wave, open_circuit


def banner(title: str) -> None:
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def main() -> None:
    p = ElectrodeParams(n_cv=2000)
    eng = Engine(p)

    # ---- 1. long constant-current charge: capacitive front, Faradaic tail
    banner("1. Constant-current charge (j = 80 A/m^3, 60 s)")
    wf = Waveform([Segment(0.0, 60.0, 80.0)])
    print(f"{'t_end[s]':>8} {'i_port[A]':>10} {'i_f[A]':>10} "
          f"{'i_c[A]':>10} {'f_far[%]':>9} {'f_cap[%]':>9}")
    for horizon in [0.05, 0.5, 5.0, 15.0, 30.0, 60.0]:
        pass
    t = 0.0
    targets = [0.05, 0.5, 5.0, 15.0, 30.0, 60.0]
    for target in targets:
        rep = eng.advance(wf, target - t)
        t = target
        print(f"{rep.t_end:8.2f} {rep.i_port:10.5f} {rep.i_faradaic:10.5f} "
              f"{rep.i_capacitive:10.5f} "
              f"{100 * rep.faradaic_fraction:9.3f} "
              f"{100 * rep.capacitive_fraction:9.3f}")

    # ---- 2. square-wave reversal: sign flip and cycle counting
    banner("2. Square-wave reversal (+/-80 A/m^3, 10 s periods)")
    eng2 = Engine(p)
    wf2 = square_wave(period=10.0, amplitude=80.0, n_cycles=3)
    t = 0.0
    for _ in range(6):
        rep = eng2.advance(wf2, 5.0)
        t += 5.0
        print(f"t={rep.t_end:5.1f}s  i_port={rep.i_port:+.5f} A  "
              f"i_f={rep.i_faradaic:+.5f}  i_c={rep.i_capacitive:+.5f}  "
              f"half={eng2.half_cycles} full={eng2.full_cycles}")

    # ---- 3. open-circuit relaxation: stored double-layer energy discharges
    #         through the Faradaic path while port current stays exactly zero
    banner("3. Open-circuit relaxation after a charge pulse")
    eng3 = Engine(p)
    eng3.advance(Waveform([Segment(0.0, 2.0, 80.0)]), 2.0)
    print(f"after pulse:   E_dl = {eng3._double_layer_energy(eng3.state):.6e} J"
          f"  eta_max = {np.max(np.abs(eng3.state.eta)):.4e} V")
    wf_oc = open_circuit(40.0, t0=2.0)
    rep = eng3.advance(wf_oc, 40.0)
    print(f"after 40 s OC: E_dl = {eng3._double_layer_energy(eng3.state):.6e} J"
          f"  eta_max = {np.max(np.abs(eng3.state.eta)):.4e} V")
    print(f"port current over OC interval : {rep.i_port:.3e} A (must be 0)")
    print(f"split balance i_f + i_c       : "
          f"{rep.i_faradaic + rep.i_capacitive:.3e} A (must be 0)")

    # ---- 4. reaction-free cell: 100% capacitive, no Faradaic charge ever
    banner("4. Reaction-free cell (k0 = 0): purely capacitive behavior")
    p_noreact = ElectrodeParams(n_cv=2000, k0=0.0)
    eng4 = Engine(p_noreact)
    eng4.advance(Waveform([Segment(0.0, 5.0, 40.0)]), 5.0)
    print(f"q_port      = {eng4.q_port_nc / 1e9:.6f} C")
    print(f"q_faradaic  = {eng4.q_faradaic_nc / 1e9:.6f} C (must be 0)")
    print(f"q_capacitive= {eng4.q_capacitive_nc / 1e9:.6f} C")

    # ---- 5. saturation: fill the solid inventory to trigger j0 gating
    banner("5. Polarization / saturation: stoichiometry limit and j0 gating")
    # A deliberately small solid inventory (c_s_max=0.05 mol/m^3) with fast
    # kinetics reaches full lithiation inside the window. When theta hits its
    # upper clamp (no vacant sites) the exchange current collapses
    # (concentration gating), the Faradaic share goes to zero, and the
    # cutoff-voltage limiter keeps all states finite instead of the field
    # blowing up.
    p_dep = ElectrodeParams(n_cv=2000, k0=3e-3, c_s_max=0.05, theta0=0.5,
                            eta_cutoff=0.2)
    eng5 = Engine(p_dep)
    j_rate = 200.0
    wf5 = Waveform([Segment(0.0, 120.0, j_rate)])
    t = 0.0
    prev_j0_mean = None
    depleted = False
    while t < 120.0:
        rep = eng5.advance(wf5, 10.0)
        t += 10.0
        j0 = eng5.exchange_current_into(eng5.state, eng5._j0.copy())
        j0_mean = float(np.mean(j0))
        if prev_j0_mean is not None and j0_mean < 0.1 * prev_j0_mean:
            depleted = True
        gate = "GATED (saturated)" if depleted else "active"
        print(f"t={t:6.1f}s eta_max={rep.eta_max:.4f} "
              f"theta=[{rep.theta_min:.4f},{rep.theta_max:.4f}] "
              f"ce=[{rep.ce_min:.2f},{rep.ce_max:.2f}] "
              f"j0_mean={j0_mean:8.4f} [{gate}] "
              f"f_far={100 * rep.faradaic_fraction:6.2f}%")
        prev_j0_mean = j0_mean
    assert eng5.state.ce.min() > 0.0
    assert eng5.state.theta.min() >= p_dep.theta_eps
    assert np.abs(eng5.state.eta).max() <= p_dep.eta_cutoff + 1e-9
    assert np.all(np.isfinite(eng5.state.ce))


if __name__ == "__main__":
    main()
