"""SLO tests: 200k-CV memory budget and short-request p99 latency.

Marked as slow tests (``SLOW=1 python -m unittest``) because they run the
full 200k control-volume scale. Functional suites stay small and fast.
"""

import os
import time
import unittest

import numpy as np

from porous_electrode.engine import Engine
from porous_electrode.parameters import ElectrodeParams
from porous_electrode.waveform import Waveform, Segment, square_wave

MEMORY_BUDGET_BYTES = 600 * 1024 ** 2
P99_LATENCY_MS = 170.0
N_CV = 200_000


@unittest.skipUnless(os.environ.get("SLOW") == "1",
                     "scale SLO test; set SLOW=1 to run")
class TestScaleSLO(unittest.TestCase):
    def test_memory_under_600_mib(self):
        p = ElectrodeParams(n_cv=N_CV)
        eng = Engine(p)
        # touch every scratch array so allocations are realized
        st = eng.state
        self.assertEqual(st.eta.shape[0], N_CV)
        eng.exchange_current_into(st, eng._j0)
        eng.faradaic_current_into(st, eng._j0, eng._jf)
        used = eng.memory_bytes()
        self.assertLess(used, MEMORY_BUDGET_BYTES,
                        f"{used / 1024**2:.1f} MiB exceeds 600 MiB budget")

    def test_short_request_p99_under_170_ms(self):
        p = ElectrodeParams(n_cv=N_CV)
        eng = Engine(p)
        wf = square_wave(period=4.0, amplitude=80.0, n_cycles=25)
        # warm-up (first-call allocations excluded from the SLO measurement)
        eng.advance(wf, 0.05)
        latencies = []
        t = 0.05
        for _ in range(60):
            t0 = time.perf_counter()
            eng.advance(wf, 0.05)
            latencies.append((time.perf_counter() - t0) * 1000.0)
            t += 0.05
        p99 = float(np.percentile(latencies, 99))
        self.assertLess(p99, P99_LATENCY_MS,
                        f"p99 {p99:.1f} ms exceeds {P99_LATENCY_MS} ms")

    def test_state_arrays_are_float64_and_contiguous(self):
        p = ElectrodeParams(n_cv=N_CV)
        eng = Engine(p)
        for a in (eng.state.eta, eng.state.theta, eng.state.ce):
            self.assertEqual(a.dtype, np.float64)
            self.assertTrue(a.flags["C_CONTIGUOUS"])


if __name__ == "__main__":
    unittest.main()
