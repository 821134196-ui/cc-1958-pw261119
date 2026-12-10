"""Durability, fencing and replica fail-over tests."""

import json
import os
import tempfile
import unittest

import numpy as np

from porous_electrode.checkpoint import (CheckpointError, CheckpointStore,
                                         Fence)
from porous_electrode.engine import Engine
from porous_electrode.parameters import ElectrodeParams
from porous_electrode.service import CellEvaluationService
from porous_electrode.waveform import Waveform, Segment


def small_params(**kw):
    kw.setdefault("n_cv", 128)
    return ElectrodeParams(**kw)


def run_a_bit(engine: Engine, j=20.0, dt=1.0) -> None:
    engine.advance(Waveform([Segment(0.0, dt, j)]), dt)


class TestCheckpointStore(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.path = os.path.join(self.tmp, "cp.json")

    def test_roundtrip_preserves_state_and_counters(self):
        p = small_params()
        eng = Engine(p)
        run_a_bit(eng)
        store = CheckpointStore(self.path)
        store.commit(eng.snapshot(), Fence(1, 1))
        store2 = CheckpointStore(self.path)
        snap = store2.load()
        eng2 = Engine(small_params())
        eng2.restore(snap)
        np.testing.assert_array_equal(eng2.state.eta, eng.state.eta)
        np.testing.assert_array_equal(eng2.state.ce, eng.state.ce)
        self.assertEqual(eng2.q_port_nc, eng.q_port_nc)
        self.assertEqual(eng2.half_cycles, eng.half_cycles)
        self.assertAlmostEqual(eng2.t, eng.t)

    def test_stale_fence_rejected(self):
        p = small_params()
        eng = Engine(p)
        run_a_bit(eng)
        store = CheckpointStore(self.path)
        store.commit(eng.snapshot(), Fence(2, 5))
        with self.assertRaises(CheckpointError):
            store.commit(eng.snapshot(), Fence(2, 5))   # equal
        with self.assertRaises(CheckpointError):
            store.commit(eng.snapshot(), Fence(2, 4))   # older seq
        with self.assertRaises(CheckpointError):
            store.commit(eng.snapshot(), Fence(1, 99))  # older epoch
        # newer fence accepted
        store.commit(eng.snapshot(), Fence(3, 0))

    def test_corrupt_checkpoint_detected(self):
        p = small_params()
        eng = Engine(p)
        run_a_bit(eng)
        store = CheckpointStore(self.path)
        store.commit(eng.snapshot(), Fence(1, 1))
        with open(self.path, "rb") as fh:
            blob = json.loads(fh.read())
        blob["counters"]["q_port_nc"] += 999
        with open(self.path, "wb") as fh:
            fh.write(json.dumps(blob).encode())
        with self.assertRaises(CheckpointError):
            CheckpointStore(self.path).load()

    def test_truncated_file_detected(self):
        p = small_params()
        eng = Engine(p)
        run_a_bit(eng)
        store = CheckpointStore(self.path)
        store.commit(eng.snapshot(), Fence(1, 1))
        with open(self.path, "rb") as fh:
            raw = fh.read()
        with open(self.path, "wb") as fh:
            fh.write(raw[: len(raw) // 2])
        with self.assertRaises(CheckpointError):
            CheckpointStore(self.path).load()

    def test_restore_rejects_nonfinite_and_broken_identity(self):
        p = small_params()
        eng = Engine(p)
        good = eng.snapshot()
        bad = dict(good)
        bad["eta"] = good["eta"].copy()
        bad["eta"][0] = np.nan
        with self.assertRaises(ValueError):
            Engine(small_params()).restore(bad)
        bad2 = dict(good)
        bad2["q_capacitive_nc"] = good["q_port_nc"] + 7
        with self.assertRaises(ValueError):
            Engine(small_params()).restore(bad2)


class TestReplicaFailover(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.path = os.path.join(self.tmp, "cp.json")

    def test_counters_survive_failover_without_regression(self):
        p = small_params()
        store = CheckpointStore(self.path)
        svc = CellEvaluationService(p, store, epoch=1)
        wf = Waveform([Segment(0.0, 4.0, 25.0)])
        for k in range(4):
            svc.evaluate(wf, 1.0)
        primary_status = svc.status().to_dict()

        # standby comes up against the same durable store and promotes
        store_b = CheckpointStore(self.path)
        standby = CellEvaluationService(small_params(), store_b)
        standby.promote_replica()
        after = standby.status().to_dict()

        # physical counters carry over exactly
        for key in ("q_port_nc", "q_faradaic_nc", "q_capacitive_nc",
                    "half_cycles", "full_cycles", "time_s"):
            self.assertEqual(after[key], primary_status[key], key)
        # new epoch strictly dominates the old one
        self.assertGreater(after["epoch"], primary_status["epoch"])
        self.assertEqual(after["seq"], 1)

        # continuing on the promoted replica only increases counters
        wf2 = Waveform([Segment(4.0, 8.0, 25.0)])
        for _ in range(4):
            standby.evaluate(wf2, 1.0)
        final = standby.status().to_dict()
        self.assertGreaterEqual(final["q_port_nc"], primary_status["q_port_nc"])
        self.assertGreaterEqual(final["q_faradaic_nc"],
                                primary_status["q_faradaic_nc"])
        self.assertEqual(final["epoch"], after["epoch"])
        self.assertGreater(final["seq"], after["seq"])

    def test_old_primary_cannot_commit_after_promotion(self):
        p = small_params()
        store = CheckpointStore(self.path)
        svc = CellEvaluationService(p, store, epoch=1)
        svc.evaluate(Waveform([Segment(0.0, 1.0, 10.0)]), 1.0)
        standby_store = CheckpointStore(self.path)
        standby = CellEvaluationService(small_params(), standby_store)
        standby.promote_replica()          # epoch 2 now durable
        # stale primary still holds epoch 1 -> its next commit is fenced
        with self.assertRaises(CheckpointError):
            svc.evaluate(Waveform([Segment(1.0, 2.0, 10.0)]), 1.0)

    def test_concurrent_writers_are_serialized_by_fence(self):
        """Two processes racing to commit the same next fence: exactly one
        wins; the loser's counters cannot regress the durable checkpoint."""
        import multiprocessing as mp

        p = small_params()
        seed = Engine(p)
        run_a_bit(seed)
        CheckpointStore(self.path).commit(seed.snapshot(), Fence(1, 1))

        def writer(path, epoch, seq, q):
            try:
                st = CheckpointStore(path).load()
                local = Engine(small_params())
                local.restore(st)
                CheckpointStore(path).commit(local.snapshot(),
                                             Fence(epoch, seq))
                q.put("ok")
            except CheckpointError:
                q.put("fenced")

        ctx = mp.get_context("fork")
        q = ctx.Queue()
        procs = [ctx.Process(target=writer,
                             args=(self.path, 2, 1, q)) for _ in range(4)]
        for pr in procs:
            pr.start()
        outcomes = [q.get() for _ in procs]
        for pr in procs:
            pr.join()
        self.assertEqual(outcomes.count("ok"), 1)
        self.assertEqual(outcomes.count("fenced"), 3)
        # durable fence advanced exactly once, to (2,1)
        self.assertEqual(CheckpointStore(self.path).highest_fence,
                         Fence(2, 1))


    def test_failed_commit_rolls_back_engine_so_retry_does_not_double_count(self):
        """A fencing rejection during evaluate must leave the engine at its
        pre-request state: the speculative physics advance is discarded, so
        a caller-driven retry re-runs the same interval exactly once."""
        from unittest import mock

        p = small_params()
        store = CheckpointStore(self.path)
        svc = CellEvaluationService(p, store, epoch=1)
        svc.evaluate(Waveform([Segment(0.0, 1.0, 10.0)]), 1.0)
        checkpoint_time = svc.engine.t
        checkpoint_q = svc.engine.q_port_nc
        seq = svc._seq

        # make the durable commit fail exactly once while the physics still
        # runs; the engine must be rolled back, not left half-advanced
        with mock.patch.object(
                store, "commit",
                side_effect=CheckpointError("simulated stale fence")):
            with self.assertRaises(CheckpointError):
                svc.evaluate(Waveform([Segment(1.0, 2.0, 10.0)]), 1.0)

        self.assertEqual(svc.engine.t, checkpoint_time)
        self.assertEqual(svc.engine.q_port_nc, checkpoint_q)
        self.assertEqual(svc._seq, seq)

        # retrying against a healthy store advances the interval once only
        rep = svc.evaluate(Waveform([Segment(1.0, 2.0, 10.0)]), 1.0)
        self.assertAlmostEqual(svc.engine.t, checkpoint_time + 1.0)
        self.assertEqual(svc._seq, seq + 1)
        self.assertEqual(rep.q_port_nc,
                         svc.engine.q_port_nc - checkpoint_q)


if __name__ == "__main__":
    unittest.main()
