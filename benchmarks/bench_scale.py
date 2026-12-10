"""Benchmark: full 200k-CV SLO measurement with a detailed report.

Run:
    PYTHONPATH=src python -m benchmarks.bench_scale
"""

import time

import numpy as np

from porous_electrode.engine import Engine
from porous_electrode.parameters import ElectrodeParams
from porous_electrode.waveform import square_wave

N_CV = 200_000
REQUESTS = 100
HORIZON_S = 0.05


def main() -> None:
    p = ElectrodeParams(n_cv=N_CV)
    eng = Engine(p)
    wf = square_wave(period=4.0, amplitude=80.0, n_cycles=REQUESTS // 2 + 2)

    state_bytes = eng.state.memory_bytes()
    eng.exchange_current_into(eng.state, eng._j0)
    eng.faradaic_current_into(eng.state, eng._j0, eng._jf)
    total_bytes = eng.memory_bytes()

    # warm-up
    eng.advance(wf, HORIZON_S)
    lat = []
    substeps = []
    reports = []
    for _ in range(REQUESTS):
        t0 = time.perf_counter()
        rep = eng.advance(wf, HORIZON_S)
        lat.append((time.perf_counter() - t0) * 1000.0)
        substeps.append(rep.n_substeps)
        reports.append(rep)

    lat = np.array(lat)
    print("=" * 64)
    print(f"control volumes          : {N_CV:,}")
    print(f"state memory (3 arrays)  : {state_bytes / 1024**2:8.2f} MiB")
    print(f"engine total memory      : {total_bytes / 1024**2:8.2f} MiB"
          f"  (budget 600 MiB)")
    print(f"requests / horizon       : {REQUESTS} x {HORIZON_S*1000:.0f} ms")
    print(f"substeps per request     : min {min(substeps)} "
          f"max {max(substeps)} mean {np.mean(substeps):.1f}")
    print("-" * 64)
    print(f"latency mean             : {np.mean(lat):8.2f} ms")
    print(f"latency p50              : {np.percentile(lat, 50):8.2f} ms")
    print(f"latency p95              : {np.percentile(lat, 95):8.2f} ms")
    print(f"latency p99              : {np.percentile(lat, 99):8.2f} ms"
          f"  (SLO 170 ms)")
    print(f"latency max              : {np.max(lat):8.2f} ms")
    print("-" * 64)
    last = reports[-1]
    print(f"last i_port              : {last.i_port:8.4f} A")
    print(f"  faradaic share         : {last.faradaic_fraction:8.4f}")
    print(f"  capacitive share       : {last.capacitive_fraction:8.4f}")
    print(f"cumulative q_port        : {eng.q_port_nc / 1e9:8.4f} C")
    print(f"cumulative q_faradaic    : {eng.q_faradaic_nc / 1e9:8.4f} C")
    print(f"cumulative q_capacitive  : {eng.q_capacitive_nc / 1e9:8.4f} C")
    print(f"half / full cycles       : {eng.half_cycles} / {eng.full_cycles}")
    print(f"eta range                : "
          f"{np.min(eng.state.eta):.3e} .. {np.max(eng.state.eta):.3e} V")
    print(f"ce  range                : "
          f"{np.min(eng.state.ce):.2f} .. {np.max(eng.state.ce):.2f} mol/m3")
    print("=" * 64)
    ok = (total_bytes < 600 * 1024 ** 2
          and np.percentile(lat, 99) < 170.0)
    print("SLO RESULT:", "PASS" if ok else "FAIL")


if __name__ == "__main__":
    main()
