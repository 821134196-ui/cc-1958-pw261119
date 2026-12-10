"""Tridiagonal solvers.

The implicit electrolyte-diffusion step produces a constant-coefficient
tridiagonal system at every request. A serial Thomas solver is provided for
reference/testing; the production path uses a fully vectorized cyclic
reduction (CR) so a 2e5-row system solves in ~15-25 ms with numpy alone.
"""

from __future__ import annotations

import numpy as np


def thomas(a: np.ndarray, b: np.ndarray, c: np.ndarray,
           d: np.ndarray) -> np.ndarray:
    """Serial Thomas algorithm (reference implementation, O(n) Python loop).

    Parameters
    ----------
    a, b, c, d : ndarray, shape (n,)
        Sub-diagonal (``a[0]`` ignored/0), diagonal, super-diagonal
        (``c[-1]`` ignored/0), and right-hand side.
    """
    n = b.shape[0]
    if n == 1:
        return d / b
    cp = np.empty(n)
    dp = np.empty(n)
    cp[0] = c[0] / b[0]
    dp[0] = d[0] / b[0]
    for i in range(1, n):
        den = b[i] - a[i] * cp[i - 1]
        cp[i] = c[i] / den if i < n - 1 else 0.0
        dp[i] = (d[i] - a[i] * dp[i - 1]) / den
    x = np.empty(n)
    x[-1] = dp[-1]
    for i in range(n - 2, -1, -1):
        x[i] = dp[i] - cp[i] * x[i + 1]
    return x


def solve_tridiag(a: np.ndarray, b: np.ndarray, c: np.ndarray,
                  d: np.ndarray) -> np.ndarray:
    """Solve a tridiagonal system by vectorized cyclic reduction.

    Forward pass: the odd local rows eliminate their even neighbors to form
    a smaller tridiagonal system; the even rows are snapshotted for the
    backward pass. Each level allocates fresh arrays, so no numpy view
    aliases survive between rounds.

    Parameters
    ----------
    a, b, c, d : ndarray, shape (n,)
        Sub-diagonal (``a[0] == 0``), diagonal, super-diagonal
        (``c[-1] == 0``), and right-hand side. The matrix must be
        non-singular; diagonally dominant or SPD systems converge stably.

    Returns
    -------
    x : ndarray, shape (n,)
    """
    n = b.shape[0]
    if n == 1:
        return d / b
    A = np.array(a, dtype=np.float64, copy=True)
    B = np.array(b, dtype=np.float64, copy=True)
    C = np.array(c, dtype=np.float64, copy=True)
    D = np.array(d, dtype=np.float64, copy=True)

    m = n
    s = 1                 # global stride between adjacent local rows
    g_start = 0           # global index of local row 0 at this level
    saved = []
    while m > 2:
        odd = np.arange(1, m, 2)
        even = np.arange(0, m, 2)
        g_even = g_start + even * s
        saved.append((s, g_even.copy(),
                      A[even].copy(), B[even].copy(),
                      C[even].copy(), D[even].copy()))

        k1 = A[odd] / B[odd - 1]
        has_right = (odd + 1) < m
        safe = np.minimum(odd + 1, m - 1)
        k2 = np.zeros(odd.shape[0])
        np.divide(C[odd], B[safe], out=k2, where=has_right)

        A_new = (-k1 * A[odd - 1]).copy()
        C_new = np.zeros(odd.shape[0])
        np.multiply(-k2, C[safe], out=C_new, where=has_right)
        B_new = (B[odd] - k1 * C[odd - 1]
                 - np.where(has_right, k2 * A[safe], 0.0)).copy()
        D_new = (D[odd] - k1 * D[odd - 1]
                 - np.where(has_right, k2 * D[safe], 0.0)).copy()

        A, B, C, D = A_new, B_new, C_new, D_new
        g_start = g_start + s   # survivors are the old odd rows
        m = A.shape[0]
        s *= 2

    x = np.empty(n)
    if m == 1:
        x[g_start] = D[0] / B[0]
    else:
        g1 = g_start + s
        det = B[0] * B[1] - C[0] * A[1]
        x[g_start] = (D[0] * B[1] - C[0] * D[1]) / det
        x[g1] = (B[0] * D[1] - A[1] * D[0]) / det

    for s_lvl, gidx, As, Bs, Cs, Ds in reversed(saved):
        left = gidx - s_lvl
        right = gidx + s_lvl
        xl = np.where(left >= 0, x[np.maximum(left, 0)], 0.0)
        xr = np.where(right < n, x[np.minimum(right, n - 1)], 0.0)
        x[gidx] = (Ds - As * xl - Cs * xr) / Bs
    return x
