"""Cell evaluation service: request API, durable commits and fail-over.

The service is the object a charging-strategy caller talks to. Each
``evaluate`` call advances the engine over one short request horizon against
a current waveform and returns the capacitive / Faradaic current split plus
the cumulative (never-regressing) charge and cycle counters. Checkpoints are
committed with an incrementing sequence number under a replica epoch; a
replica promotion on fail-over opens a new epoch so any stale primary is
permanently fenced out.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

from .checkpoint import CheckpointError, CheckpointStore, Fence
from .engine import Engine, StepReport
from .parameters import ElectrodeParams
from .waveform import Waveform


@dataclass
class ServiceStatus:
    epoch: int
    seq: int
    time_s: float
    q_port_nc: int
    q_faradaic_nc: int
    q_capacitive_nc: int
    half_cycles: int
    full_cycles: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "epoch": self.epoch, "seq": self.seq,
            "time_s": self.time_s,
            "q_port_nc": self.q_port_nc,
            "q_faradaic_nc": self.q_faradaic_nc,
            "q_capacitive_nc": self.q_capacitive_nc,
            "half_cycles": self.half_cycles,
            "full_cycles": self.full_cycles,
        }


class CellEvaluationService:
    """Stateful, durable facade over :class:`Engine`."""

    def __init__(self, params: ElectrodeParams, store: CheckpointStore,
                 epoch: int = 1):
        self.params = params
        self.store = store
        self.engine = Engine(params)
        self.epoch = int(epoch)
        self._seq = 0
        if store.highest_fence is not None:
            self._adopt_checkpoint()

    # ------------------------------------------------------------------ #
    def _adopt_checkpoint(self) -> None:
        snap = self.store.load()
        if snap["eta"].shape[0] != self.params.n_cv:
            raise CheckpointError("checkpoint n_cv does not match service")
        self.engine.restore(snap)
        fence = self.store.highest_fence
        assert fence is not None
        # join the durable epoch; continue after its last sequence number
        self.epoch = fence.epoch
        self._seq = fence.seq

    def evaluate(self, waveform: Waveform, horizon: float,
                 commit: bool = True) -> StepReport:
        """Run one short request and (optionally) durably checkpoint it.

        When committing, the request is atomic from the caller's point of
        view: if the durable commit is rejected (e.g. a stale-fence
        fail-over), the in-memory engine and sequence are rolled back to the
        pre-request snapshot before the error propagates, so a retry re-runs
        the same interval instead of double-advancing the physics.
        """
        saved = self.engine.snapshot() if commit else None
        report = self.engine.advance(waveform, horizon)
        if not commit:
            return report
        next_seq = self._seq + 1
        try:
            self.store.commit(self.engine.snapshot(),
                              Fence(self.epoch, next_seq))
        except CheckpointError:
            # durable state never moved; discard the speculative advance so
            # counters/time cannot drift ahead of what is on disk
            self.engine.restore(saved)
            raise
        self._seq = next_seq
        return report

    # ------------------------------------------------------------------ #
    def promote_replica(self, new_epoch: Optional[int] = None) -> Fence:
        """Promote a standby replica to primary.

        The new epoch must exceed every epoch previously committed; it
        defaults to ``highest.epoch + 1``. Sequence numbers restart at 0
        inside the new epoch, but all physical counters carry over from the
        adopted checkpoint and therefore cannot regress.
        """
        highest = self.store.highest_fence
        if highest is None:
            raise CheckpointError("cannot promote before any checkpoint")
        if new_epoch is None:
            new_epoch = highest.epoch + 1
        if new_epoch <= highest.epoch:
            raise CheckpointError(
                f"new epoch {new_epoch} must exceed {highest.epoch}")
        self.epoch = int(new_epoch)
        self._seq = 0
        # first commit under the new epoch re-anchors the durable fence
        self._seq += 1
        fence = self.store.commit(self.engine.snapshot(),
                                  Fence(self.epoch, self._seq))
        return fence

    def status(self) -> ServiceStatus:
        e = self.engine
        return ServiceStatus(
            epoch=self.epoch, seq=self._seq, time_s=e.t,
            q_port_nc=e.q_port_nc, q_faradaic_nc=e.q_faradaic_nc,
            q_capacitive_nc=e.q_capacitive_nc,
            half_cycles=e.half_cycles, full_cycles=e.full_cycles)

    def memory_bytes(self) -> int:
        return self.engine.memory_bytes()
