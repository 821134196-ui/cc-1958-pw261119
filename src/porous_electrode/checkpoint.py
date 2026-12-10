"""Durable checkpoints with atomic replacement and epoch/sequence fencing.

On-disk layout (single file, JSON envelope)::

    {
      "format": "porous-electrode-cp/1",
      "epoch": <int>,          # replica incarnation, monotonic
      "seq":   <int>,          # commit sequence within an epoch
      "n_cv":  <int>,
      "time_s": <float>,
      "counters": {q_port_nc, q_faradaic_nc, q_capacitive_nc,
                   half_cycles, full_cycles, last_sign},
      "arrays": {"eta": "<base64 gzip float64 LE>", ...},
      "crc32": "<hex>"         # over every field except crc32 itself
    }

Writes go to a temp file in the same directory and are ``os.replace``-d into
place, so a reader never sees a torn file. Every load verifies the checksum
and the fencing token: a stale replica may not overwrite a newer checkpoint,
which is what keeps cycle counts and historical charge from regressing after
a fail-over.
"""

from __future__ import annotations

import base64
import contextlib
import fcntl
import gzip
import json
import os
import tempfile
import zlib
from dataclasses import dataclass
from typing import Any, Dict

import numpy as np

FORMAT = "porous-electrode-cp/1"
_ARRAY_KEYS = ("eta", "theta", "ce")


class CheckpointError(RuntimeError):
    """Raised on corrupt, incompatible, or fencing-rejected checkpoints."""


@dataclass(frozen=True)
class Fence:
    epoch: int
    seq: int

    def is_newer_than(self, other: "Fence") -> bool:
        return (self.epoch, self.seq) > (other.epoch, other.seq)


def _encode_array(a: np.ndarray) -> str:
    raw = np.ascontiguousarray(a, dtype=np.float64).tobytes()
    return base64.b64encode(gzip.compress(raw, compresslevel=6)).decode("ascii")


def _decode_array(token: str) -> np.ndarray:
    raw = gzip.decompress(base64.b64decode(token.encode("ascii")))
    # copy(): frombuffer returns a read-only view, which would make the
    # restored engine state immutable on the next in-place update.
    return np.frombuffer(raw, dtype=np.float64).copy()


def _payload_checksum(payload: Dict[str, Any]) -> str:
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return f"{zlib.crc32(blob):08x}"


@contextlib.contextmanager
def _file_lock(lock_path: str):
    """Process-scoped exclusive lock serializing co-located checkpoint
    writers, closing the read-fence/replace TOCTOU window."""
    fd = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


class CheckpointStore:
    """File-backed checkpoint directory with fencing and strict validation."""

    def __init__(self, path: str, strict: bool = True):
        self.path = path
        self.strict = strict
        self._highest: Fence | None = None
        if os.path.exists(path):
            self._highest = self._read_fence(path)

    # ------------------------------------------------------------------ #
    def _read_fence(self, path: str) -> Fence:
        envelope = self._read_envelope(path)
        return Fence(int(envelope["epoch"]), int(envelope["seq"]))

    def _read_envelope(self, path: str) -> Dict[str, Any]:
        try:
            with open(path, "rb") as fh:
                envelope = json.loads(fh.read().decode("utf-8"))
        except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise CheckpointError(f"unreadable checkpoint: {exc}") from exc
        if envelope.get("format") != FORMAT:
            raise CheckpointError("unknown checkpoint format/version")
        stored = envelope.pop("crc32", None)
        if stored is None:
            raise CheckpointError("checkpoint missing crc32")
        actual = _payload_checksum(envelope)
        if actual != stored:
            raise CheckpointError(
                f"checkpoint checksum mismatch: {stored} != {actual}")
        envelope["crc32"] = stored
        return envelope

    # ------------------------------------------------------------------ #
    def commit(self, snapshot: Dict[str, Any], fence: Fence) -> Fence:
        """Persist ``snapshot`` under ``fence``; reject stale fencing.

        A commit is accepted only when its (epoch, seq) strictly exceeds the
        highest fence durably recorded *on disk*. The fence re-read and the
        atomic replacement happen inside one exclusive file lock, so a
        partitioned old primary is fenced even if its in-memory view predates
        a replica promotion, and co-located writers cannot interleave a stale
        read with a replacement (TOCTOU). The new fence is returned.
        """
        directory = os.path.dirname(os.path.abspath(self.path)) or "."
        os.makedirs(directory, exist_ok=True)
        lock_path = os.path.join(directory, ".cp-fence.lock")
        with _file_lock(lock_path):
            on_disk = self._read_fence(self.path) \
                if os.path.exists(self.path) else self._highest
            if on_disk is not None and not fence.is_newer_than(on_disk):
                raise CheckpointError(
                    f"stale fence {fence} rejected; "
                    f"on-disk highest is {on_disk}")

            n_cv = int(snapshot["eta"].shape[0])
            arrays = {
                k: _encode_array(np.asarray(snapshot[k], dtype=np.float64))
                for k in _ARRAY_KEYS}
            counters = {
                "q_port_nc": int(snapshot["q_port_nc"]),
                "q_faradaic_nc": int(snapshot["q_faradaic_nc"]),
                "q_capacitive_nc": int(snapshot["q_capacitive_nc"]),
                "half_cycles": int(snapshot["half_cycles"]),
                "full_cycles": int(snapshot["full_cycles"]),
                "last_sign": int(snapshot["last_sign"]),
            }
            envelope_no_crc: Dict[str, Any] = {
                "format": FORMAT,
                "epoch": int(fence.epoch),
                "seq": int(fence.seq),
                "n_cv": n_cv,
                "time_s": float(snapshot["time_s"]),
                "counters": counters,
                "arrays": arrays,
            }
            envelope = dict(envelope_no_crc)
            envelope["crc32"] = _payload_checksum(envelope_no_crc)

            fd, tmp = tempfile.mkstemp(prefix=".cp-", suffix=".tmp",
                                       dir=directory)
            try:
                with os.fdopen(fd, "wb") as fh:
                    fh.write(json.dumps(envelope).encode("utf-8"))
                    fh.flush()
                    os.fsync(fh.fileno())
                os.replace(tmp, self.path)
                self._fsync_dir(directory)
            except BaseException:
                if os.path.exists(tmp):
                    os.unlink(tmp)
                raise
        self._highest = fence
        return fence

    def load(self) -> Dict[str, Any]:
        """Read and validate the latest checkpoint into an engine snapshot."""
        envelope = self._read_envelope(self.path)
        n_cv = int(envelope["n_cv"])
        arrays = {}
        for k in _ARRAY_KEYS:
            arr = _decode_array(envelope["arrays"][k])
            if arr.shape != (n_cv,):
                raise CheckpointError(
                    f"array {k} length {arr.shape} != n_cv {n_cv}")
            arrays[k] = arr
        counters = envelope["counters"]
        snap: Dict[str, Any] = {"time_s": float(envelope["time_s"])}
        snap.update(arrays)
        snap.update(counters)
        self._highest = Fence(int(envelope["epoch"]), int(envelope["seq"]))
        return snap

    @property
    def highest_fence(self) -> Fence | None:
        return self._highest

    @staticmethod
    def _fsync_dir(directory: str) -> None:
        if not os.path.isdir(directory):
            return
        try:
            fd = os.open(directory, os.O_RDONLY)
        except OSError:
            return
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
