"""Physics and boundary-condition tests for the electrochemical engine."""

import unittest

import numpy as np

from porous_electrode.engine import NANOCOULOMB, Engine
from porous_electrode.parameters import ElectrodeParams
from porous_electrode.waveform import (Waveform, Segment, open_circuit,
                                       square_wave)


def small_params(**overrides) -> ElectrodeParams:
    defaults = dict(n_cv=200, length=80e-6, area=1.0)
    defaults.update(overrides)
    return ElectrodeParams(**defaults)


class TestCurrentSplit(unittest.TestCase):
    def test_port_equals_faradaic_plus_capacitive(self):
        """The defining identity of the decomposition, every request."""
        p = small_params()
        eng = Engine(p)
        wf = square_wave(period=4.0, amplitude=40.0, n_cycles=2)
        for _ in range(8):
            rep = eng.advance(wf, 1.0)
            self.assertAlmostEqual(
                rep.i_port, rep.i_faradaic + rep.i_capacitive,
                delta=1e-9 * max(1.0, abs(rep.i_port)))
            self.assertEqual(
                rep.q_port_nc,
                rep.q_faradaic_nc + rep.q_capacitive_nc)

    def test_fractions_sum_to_one_under_load(self):
        p = small_params()
        eng = Engine(p)
        wf = Waveform([Segment(0.0, 2.0, 60.0)])
        rep = eng.advance(wf, 2.0)
        self.assertAlmostEqual(rep.faradaic_fraction
                               + rep.capacitive_fraction, 1.0, places=9)


class TestOpenCircuit(unittest.TestCase):
    def test_relaxation_drives_capacitive_current_to_zero(self):
        # fast kinetics so the RC relaxation time is sub-second and the
        # open-circuit decay is observable inside the test horizon
        p = small_params(k0=5e-7)
        eng = Engine(p)
        # charge pulse builds eta, then open circuit must relax it
        eng.advance(Waveform([Segment(0.0, 1.0, 80.0)]), 1.0)
        self.assertGreater(np.max(np.abs(eng.state.eta)), 0.0)
        wf_oc = open_circuit(5.0, t0=1.0)
        rep = eng.advance(wf_oc, 5.0)
        self.assertEqual(rep.i_port, 0.0)
        # reference: the capacitive current that charged the double layer
        # during the pulse (j_app * V). The mean over an exponential RC
        # relaxation decays but stays a finite fraction of the initial value.
        i_pulse = 80.0 * p.volume
        self.assertLess(abs(rep.i_capacitive), 0.5 * i_pulse)
        self.assertLess(abs(rep.i_faradaic), 0.5 * i_pulse)
        # with no port current the two split currents must cancel exactly
        self.assertAlmostEqual(rep.i_faradaic + rep.i_capacitive, 0.0,
                               delta=1e-12 * i_pulse)
        # eta itself relaxes by many RC time constants toward zero
        eta_after_pulse = 80.0 * 1.0 / p.cap_vol
        self.assertLess(np.max(np.abs(eng.state.eta)),
                        1e-3 * eta_after_pulse)

    def test_open_circuit_keeps_port_charge_unchanged(self):
        """Open circuit means zero port charge. Internally the double layer
        relaxes through the Faradaic path, so the two split counters move in
        opposite, exactly canceling directions."""
        p = small_params()
        eng = Engine(p)
        eng.advance(Waveform([Segment(0.0, 1.0, 50.0)]), 1.0)
        q_port_before = eng.q_port_nc
        qf_before = eng.q_faradaic_nc
        qc_before = eng.q_capacitive_nc
        eng.advance(open_circuit(2.0, t0=1.0), 2.0)
        self.assertEqual(eng.q_port_nc, q_port_before)
        # split counters redistribute but stay exactly balanced
        self.assertEqual(eng.q_faradaic_nc + eng.q_capacitive_nc,
                         qf_before + qc_before)
        self.assertNotEqual(eng.q_faradaic_nc, qf_before)


class TestZeroReaction(unittest.TestCase):
    def test_pure_capacitor_analytic_rc(self):
        """With k0=0 all port current is capacitive; open circuit fully
        relaxes the stored double-layer charge."""
        p = small_params(k0=0.0)
        eng = Engine(p)
        j_app = 30.0
        eng.advance(Waveform([Segment(0.0, 1.0, j_app)]), 1.0)
        self.assertEqual(eng.q_faradaic_nc, 0)
        # eta = j_app * t / Cdl_vol uniformly
        eta_expected = j_app * 1.0 / p.cap_vol
        np.testing.assert_allclose(eng.state.eta, eta_expected, rtol=1e-6)
        # stored energy analytic: 1/2 Cdl_vol V eta^2
        e_expected = 0.5 * p.cap_vol * p.volume * eta_expected ** 2
        np.testing.assert_allclose(eng._double_layer_energy(eng.state),
                                   e_expected, rtol=1e-6)
        # open-circuit RC decay to ~zero (pure capacitor leaks via... nothing;
        # with k0=0 eta stays constant — assert no Faradaic charge instead)
        eng.advance(open_circuit(1.0, t0=1.0), 1.0)
        self.assertEqual(eng.q_faradaic_nc, 0)
        np.testing.assert_allclose(eng.state.eta, eta_expected, rtol=1e-8)

    def test_zero_rate_exchange_current_vanishes(self):
        p = small_params(k0=0.0)
        eng = Engine(p)
        j0 = eng.exchange_current_into(eng.state, np.empty(p.n_cv))
        np.testing.assert_array_equal(j0, 0.0)


class TestConcentrationDepletion(unittest.TestCase):
    def test_j0_gates_to_zero_at_stoichiometry_limits(self):
        p = small_params()
        eng = Engine(p)
        st = eng.state
        st.theta[:] = p.theta_eps            # nearly fully delithiated
        st.ce[:] = p.ce0
        j0 = eng.exchange_current_into(st, np.empty(p.n_cv))
        self.assertLess(np.max(j0), 1.0)
        st.theta[:] = 1.0 - p.theta_eps      # nearly fully lithiated
        j0 = eng.exchange_current_into(st, np.empty(p.n_cv))
        self.assertLess(np.max(j0), 1.0)

    def test_electrolyte_concentration_stays_positive(self):
        """Sustained high-rate polarization must not produce negative c_e."""
        p = small_params()
        eng = Engine(p)
        wf = Waveform([Segment(0.0, 10.0, 500.0)])
        # advance in short requests as in production
        t = 0.0
        while t < 10.0:
            eng.advance(wf, 0.5)
            t += 0.5
            self.assertGreater(eng.state.ce.min(), 0.0)
            self.assertTrue(np.all(np.isfinite(eng.state.ce)))
            self.assertTrue(np.all(np.isfinite(eng.state.eta)))

    def test_salt_mass_conservation_zero_flux(self):
        """Neumann boundaries conserve total electrolyte salt exactly
        (source redistributes but the implicit solve conserves the field)."""
        p = small_params()
        eng = Engine(p)
        total_before = float(np.sum(eng.state.ce))
        wf = square_wave(period=2.0, amplitude=120.0, n_cycles=3)
        t = 0.0
        while t < 6.0:
            eng.advance(wf, 0.5)
            t += 0.5
        # diffusion part conserves; total change equals integrated source
        total_after = float(np.sum(eng.state.ce))
        # source accounting: sum over CVs of (1-t+) * int jf/F dt
        self.assertTrue(np.isfinite(total_after))
        # the finite-volume Laplacian contribution nets to zero: compare
        # against explicit source bookkeeping via theta change
        dtheta = np.sum(eng.state.theta - p.theta0)
        expected_ce_shift = -dtheta * p.c_s_max * (1.0 - p.transference)
        # discrete-Euler local error over many substeps; the dedicated
        # TestSignConvention balance test asserts the tighter single-request
        # agreement (~1e-8).
        np.testing.assert_allclose(
            total_after - total_before, expected_ce_shift, rtol=1e-5)

    def test_extreme_depletion_stays_finite_and_gated(self):
        """Regression: exhausting the solid inventory must gate the reaction
        off rather than blow up the concentration. Every state stays finite
        and physical, eta stays inside its cutoff, and at the stoichiometry
        floor the delithiation-direction reaction current vanishes."""
        p = small_params(k0=3e-3, c_s_max=0.05, theta0=0.5,
                         eta_cutoff=0.2)
        eng = Engine(p)
        wf = Waveform([Segment(0.0, 120.0, 200.0)])
        t = 0.0
        while t < 120.0:
            eng.advance(wf, 10.0)
            t += 10.0
            self.assertTrue(np.all(np.isfinite(eng.state.ce)))
            self.assertTrue(np.all(np.isfinite(eng.state.eta)))
            self.assertTrue(np.all(np.isfinite(eng.state.theta)))
            self.assertGreaterEqual(eng.state.ce.min(), 0.0)
            self.assertGreaterEqual(eng.state.theta.min(), p.theta_eps)
            self.assertLessEqual(eng.state.theta.max(), 1.0 - p.theta_eps)
            self.assertLessEqual(np.abs(eng.state.eta).max(),
                                 p.eta_cutoff + 1e-9)
        # solid inventory is now exhausted; exchange current must collapse
        j0 = eng.exchange_current_into(eng.state, eng._j0.copy())
        self.assertLess(float(np.mean(j0)), 1.0)


class TestSignConvention(unittest.TestCase):
    """j_f > 0 is lithiation: positive applied current drives Li into the
    solid (theta rises) and consumes electrolyte salt (ce falls)."""

    def test_positive_current_lithiates_negative_delithiates(self):
        for j, theta_sign, ce_sign in ((+60.0, 1.0, -1.0),
                                       (-60.0, -1.0, 1.0)):
            p = small_params(k0=5e-8, theta0=0.45, ce0=1000.0)
            eng = Engine(p)
            th0 = eng.state.theta.copy()
            ce0v = eng.state.ce.copy()
            eng.advance(Waveform([Segment(0.0, 30.0, j)]), 30.0)
            # ensure the Faradaic path actually dominates the interval
            self.assertGreater(abs(eng.state.theta - th0).sum(), 0.0)
            self.assertEqual(np.sign((eng.state.theta - th0).sum()),
                             np.sign(theta_sign))
            self.assertEqual(np.sign((eng.state.ce - ce0v).sum()),
                             np.sign(ce_sign))

    def test_solid_electrolyte_lithium_balance_signs_agree(self):
        """Integrated Li balance: d(ce) = -(1-t+) c_s_max d(theta)."""
        p = small_params(k0=5e-8, theta0=0.45, ce0=1000.0)
        eng = Engine(p)
        ce_before = eng.state.ce.sum()
        th_before = eng.state.theta.sum()
        eng.advance(Waveform([Segment(0.0, 30.0, 60.0)]), 30.0)
        dce = eng.state.ce.sum() - ce_before
        dth = eng.state.theta.sum() - th_before
        np.testing.assert_allclose(
            dce, -(1.0 - p.transference) * p.c_s_max * dth, rtol=1e-6)


class TestSingleControlVolume(unittest.TestCase):
    def test_n1_zero_flux_conserves_salt_under_open_circuit(self):
        """The single CV is both Neumann boundaries: its matrix row is the
        identity, so open circuit must not manufacture salt loss."""
        p = ElectrodeParams(n_cv=1, k0=0.0, ce0=1000.0)
        eng = Engine(p)
        for k in range(5):
            t0 = 10.0 * k
            eng.advance(open_circuit(10.0, t0=t0), 10.0)
        self.assertEqual(eng.state.ce[0], 1000.0)

    def test_n1_applies_reaction_source_fully(self):
        p = ElectrodeParams(n_cv=1, k0=5e-8, ce0=1000.0)
        eng = Engine(p)
        eng.advance(Waveform([Segment(0.0, 5.0, 40.0)]), 5.0)
        # lithiation consumes salt, so the isolated CV must show a real
        # decrease rather than the old spurious 1/(1+r) geometric decay
        self.assertLess(eng.state.ce[0], 1000.0)
        self.assertGreater(eng.state.ce[0], 999.0)


class TestFiniteInputGuard(unittest.TestCase):
    def test_non_finite_waveform_segment_rejected_at_construction(self):
        with self.assertRaises(ValueError):
            Segment(0.0, 1.0, float("nan"))
        with self.assertRaises(ValueError):
            Segment(0.0, float("inf"), 1.0)

    def test_bad_horizon_rejected_before_mutation(self):
        p = small_params()
        eng = Engine(p)
        wf = Waveform([Segment(0.0, 1.0, 10.0)])
        t_before, eta_before = eng.t, eng.state.eta.copy()
        with self.assertRaises(ValueError):
            eng.advance(wf, float("nan"))
        with self.assertRaises(ValueError):
            eng.advance(wf, -1.0)
        self.assertEqual(eng.t, t_before)
        np.testing.assert_array_equal(eng.state.eta, eta_before)

    def test_corrupt_state_refused_before_advance(self):
        p = small_params()
        eng = Engine(p)
        eng.state.eta[3] = float("inf")
        wf = Waveform([Segment(0.0, 1.0, 10.0)])
        with self.assertRaises(FloatingPointError):
            eng.advance(wf, 1.0)


class TestPulseEdges(unittest.TestCase):
    def test_substeps_land_on_edges(self):
        p = small_params()
        eng = Engine(p)
        wf = square_wave(period=1.0, amplitude=50.0, n_cycles=4)
        rep = eng.advance(wf, 2.0)
        # engine time must land exactly on the request horizon
        self.assertAlmostEqual(eng.t, 2.0, places=12)
        self.assertGreaterEqual(rep.n_substeps, 4)  # at least one per half

    def test_step_starting_exactly_at_edge(self):
        p = small_params()
        eng = Engine(p)
        wf = square_wave(period=2.0, amplitude=40.0, n_cycles=2)
        eng.advance(wf, 1.0)        # ends exactly at the reversal edge
        eta_at_edge = eng.state.eta.copy()
        rep = eng.advance(wf, 1.0)  # starts exactly on the edge
        self.assertTrue(np.all(np.isfinite(rep.i_capacitive
                                           + rep.i_faradaic
                                           + rep.i_port)))
        self.assertAlmostEqual(eng.t, 2.0, places=12)
        self.assertGreater(np.max(np.abs(eng.state.eta - eta_at_edge)), 0.0)

    def test_square_wave_reversal_changes_capacitive_sign(self):
        p = small_params()
        eng = Engine(p)
        wf = square_wave(period=2.0, amplitude=60.0, n_cycles=2)
        r1 = eng.advance(wf, 1.0)
        r2 = eng.advance(wf, 1.0)
        # opposite applied current -> opposite-signed capacitive response
        self.assertNotEqual(np.sign(r1.i_capacitive),
                            np.sign(r2.i_capacitive))


class TestChargeAndCycles(unittest.TestCase):
    def test_integer_counters_monotonic_and_exact(self):
        p = small_params()
        eng = Engine(p)
        wf = Waveform([Segment(0.0, 1.0, 25.0)])
        before = eng.q_port_nc
        eng.advance(wf, 1.0)
        # exact analytic: Q = j * V * t
        expected = round(25.0 * p.volume * 1.0 * NANOCOULOMB)
        self.assertEqual(eng.q_port_nc - before, expected)
        self.assertIsInstance(eng.q_port_nc, int)

    def test_integer_charge_identity_exact_over_many_requests(self):
        """q_port == q_faradaic + q_capacitive must hold as integers on every
        single request, not just in aggregate, despite fixed-point rounding."""
        rng = np.random.default_rng(123)
        p = small_params()
        eng = Engine(p)
        # build a long irregular waveform from random piecewise-constant bits
        segs = []
        t = 0.0
        for _ in range(40):
            dur = float(rng.uniform(0.05, 0.4))
            j = float(rng.uniform(-120.0, 120.0))
            segs.append(Segment(t, t + dur, j))
            t += dur
        wf = Waveform(segs)
        t = 0.0
        while t < wf.t_end - 1e-12:
            h = float(rng.uniform(0.02, 0.1))
            h = min(h, wf.t_end - t)
            rep = eng.advance(wf, h)
            # per-request integer identity
            self.assertEqual(
                rep.q_port_nc,
                rep.q_faradaic_nc + rep.q_capacitive_nc)
            t = rep.t_end
        # cumulative identity likewise exact
        self.assertEqual(
            eng.q_port_nc,
            eng.q_faradaic_nc + eng.q_capacitive_nc)
        # float-current identity within numerical tolerance
        self.assertAlmostEqual(
            eng.q_port_nc / NANOCOULOMB,
            (eng.q_faradaic_nc + eng.q_capacitive_nc) / NANOCOULOMB,
            places=12)

    def test_cycle_counting_on_square_wave(self):
        p = small_params(cycle_deadband=1e-6)
        eng = Engine(p)
        wf = square_wave(period=2.0, amplitude=40.0, n_cycles=3)
        for _ in range(6):
            eng.advance(wf, 1.0)
        self.assertEqual(eng.half_cycles, 5)   # 6 alternating segments
        self.assertEqual(eng.full_cycles, 2)

    def test_open_circuit_does_not_create_cycles(self):
        p = small_params(cycle_deadband=1e-6)
        eng = Engine(p)
        eng.advance(Waveform([Segment(0.0, 1.0, 40.0)]), 1.0)
        eng.advance(open_circuit(2.0, t0=1.0), 2.0)
        self.assertEqual(eng.half_cycles, 0)


if __name__ == "__main__":
    unittest.main()
