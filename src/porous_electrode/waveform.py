"""Piecewise-constant applied-current waveforms and edge-aware stepping.

The scheduler must never step *across* a pulse edge: substeps are clipped so
that each substep ends exactly on a segment boundary. This keeps the square
wave / open-circuit transitions exact rather than smeared over a dt.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence

import numpy as np


@dataclass(frozen=True)
class Segment:
    """Constant applied current density [A/m^3] over [t_start, t_end)."""

    t_start: float
    t_end: float
    j_app: float

    def __post_init__(self) -> None:
        if self.t_end <= self.t_start:
            raise ValueError("segment must have positive duration")
        for name, value in (("t_start", self.t_start),
                            ("t_end", self.t_end),
                            ("j_app", self.j_app)):
            if not np.isfinite(value):
                raise ValueError(f"segment {name} must be finite, got {value}")


class Waveform:
    """Piecewise-constant current-density schedule."""

    def __init__(self, segments: Sequence[Segment]):
        segs = sorted(segments, key=lambda s: s.t_start)
        for prev, nxt in zip(segs, segs[1:]):
            if not np.isclose(prev.t_end, nxt.t_start):
                raise ValueError(
                    f"gap/overlap between segments: {prev.t_end} vs "
                    f"{nxt.t_start}")
        if not segs:
            raise ValueError("waveform needs at least one segment")
        self._segments: List[Segment] = list(segs)
        self._starts = np.array([s.t_start for s in segs])
        self._ends = np.array([s.t_end for s in segs])
        self._curr = np.array([s.j_app for s in segs])

    @property
    def t_end(self) -> float:
        return float(self._ends[-1])

    @property
    def segments(self) -> List[Segment]:
        return list(self._segments)

    def current_at(self, t: float) -> float:
        """Current density at time t; beyond the schedule it is open circuit."""
        if t < self._starts[0] or t >= self.t_end:
            return 0.0
        idx = int(np.searchsorted(self._ends, t, side="right"))
        idx = min(idx, len(self._curr) - 1)
        return float(self._curr[idx])

    def next_edge(self, t: float) -> float:
        """Smallest segment boundary strictly greater than t, else t_end."""
        future = self._ends[self._ends > t + 1e-15]
        if future.size == 0:
            return self.t_end
        return float(future[0])

    def clipped_step(self, t: float, dt_want: float) -> float:
        """Largest dt <= dt_want that does not cross a pulse edge."""
        edge = self.next_edge(t)
        remaining = edge - t
        if remaining <= 0.0:
            return 0.0
        return float(min(dt_want, remaining))


def square_wave(period: float, amplitude: float, n_cycles: int,
                t0: float = 0.0) -> Waveform:
    """Symmetric +/- amplitude square wave (half-period each)."""
    half = period / 2.0
    segs = []
    t = t0
    for k in range(2 * n_cycles):
        j = amplitude if k % 2 == 0 else -amplitude
        segs.append(Segment(t, t + half, j))
        t += half
    return Waveform(segs)


def open_circuit(duration: float, t0: float = 0.0) -> Waveform:
    """Zero-current (open circuit) relaxation interval."""
    return Waveform([Segment(t0, t0 + duration, 0.0)])


def pulse_train(period: float, pulse_width: float, amplitude: float,
                n_pulses: int, t0: float = 0.0) -> Waveform:
    """Rectangular pulses separated by open-circuit gaps."""
    if pulse_width >= period:
        raise ValueError("pulse_width must be shorter than period")
    segs = []
    t = t0
    for _ in range(n_pulses):
        segs.append(Segment(t, t + pulse_width, amplitude))
        segs.append(Segment(t + pulse_width, t + period, 0.0))
        t += period
    return Waveform(segs)
