"""Tests for waveform construction and edge-aligned stepping."""

import unittest

from porous_electrode.waveform import (Segment, Waveform, open_circuit,
                                       pulse_train, square_wave)


class TestWaveform(unittest.TestCase):
    def test_square_wave_levels_and_edges(self):
        wf = square_wave(period=2.0, amplitude=10.0, n_cycles=2)
        self.assertAlmostEqual(wf.t_end, 4.0)
        self.assertEqual(wf.current_at(0.0), 10.0)
        self.assertEqual(wf.current_at(0.999), 10.0)
        self.assertEqual(wf.current_at(1.0), -10.0)
        self.assertEqual(wf.current_at(3.5), -10.0)

    def test_open_circuit_is_zero(self):
        wf = open_circuit(5.0)
        self.assertEqual(wf.current_at(2.5), 0.0)
        self.assertEqual(wf.current_at(0.0), 0.0)

    def test_pulse_train_gaps(self):
        wf = pulse_train(period=1.0, pulse_width=0.25,
                         amplitude=4.0, n_pulses=3)
        self.assertEqual(wf.current_at(0.1), 4.0)
        self.assertEqual(wf.current_at(0.5), 0.0)
        self.assertEqual(wf.current_at(1.1), 4.0)
        self.assertAlmostEqual(wf.t_end, 3.0)

    def test_clipped_step_never_crosses_edge(self):
        wf = square_wave(period=2.0, amplitude=1.0, n_cycles=3)
        # request a huge step starting just before an edge
        dt = wf.clipped_step(0.9, 100.0)
        self.assertAlmostEqual(dt, 0.1)
        dt = wf.clipped_step(1.0, 100.0)
        self.assertAlmostEqual(dt, 1.0)
        # step ending exactly on edge is allowed
        dt = wf.clipped_step(0.5, 0.5)
        self.assertAlmostEqual(dt, 0.5)

    def test_step_ending_and_starting_on_edge(self):
        wf = square_wave(period=1.0, amplitude=1.0, n_cycles=2)
        self.assertAlmostEqual(wf.next_edge(0.0), 0.5)
        self.assertAlmostEqual(wf.next_edge(0.5), 1.0)
        # at t == edge, current already belongs to the new segment
        self.assertEqual(wf.current_at(0.5), -1.0)

    def test_rejects_gapped_segments(self):
        with self.assertRaises(ValueError):
            Waveform([Segment(0.0, 1.0, 1.0), Segment(2.0, 3.0, 1.0)])


if __name__ == "__main__":
    unittest.main()
