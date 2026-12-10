"""Tests for the cyclic-reduction tridiagonal solver."""

import unittest

import numpy as np

from porous_electrode.solver import solve_tridiag, thomas


class TestTridiag(unittest.TestCase):
    def test_dense_reference_small_sizes(self):
        rng = np.random.default_rng(7)
        for n in [1, 2, 3, 4, 5, 7, 8, 15, 16, 17, 31, 64, 100, 1000]:
            a = rng.uniform(0.1, 1.0, n)
            c = rng.uniform(0.1, 1.0, n)
            b = rng.uniform(4.0, 6.0, n)
            a[0] = 0.0
            c[-1] = 0.0
            d = rng.normal(size=n)
            M = (np.diag(b) + np.diag(a[1:], -1) + np.diag(c[:-1], 1))
            ref = np.linalg.solve(M, d)
            got = solve_tridiag(a, b, c, d)
            self.assertLess(np.max(np.abs(got - ref)), 1e-9,
                            f"n={n} dense mismatch")

    def test_matches_thomas_at_scale(self):
        rng = np.random.default_rng(11)
        n = 50_000
        r = 0.4
        a = np.full(n, -r)
        c = np.full(n, -r)
        b = np.full(n, 1.0 + 2 * r)
        a[0] = 0.0
        c[-1] = 0.0
        b[0] = b[-1] = 1.0 + r
        d = rng.normal(size=n)
        ref = thomas(a, b, c, d)
        got = solve_tridiag(a, b, c, d)
        self.assertLess(np.max(np.abs(got - ref)), 1e-10)

    def test_single_row(self):
        got = solve_tridiag(np.zeros(1), np.array([3.0]),
                            np.zeros(1), np.array([6.0]))
        self.assertEqual(got.shape, (1,))
        self.assertAlmostEqual(got[0], 2.0)


if __name__ == "__main__":
    unittest.main()
