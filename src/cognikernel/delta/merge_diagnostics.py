"""Local timing records for opt-in merge diagnostics."""
from __future__ import annotations

import json
import logging
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

_log = logging.getLogger("cognikernel.delta")
_append_lock = threading.Lock()


@dataclass
class MergeTiming:
    started_ns: int = field(default_factory=time.perf_counter_ns)
    acquire_started_ns: int | None = None
    acquired_ns: int | None = None
    prepared_pairs: int = 0
    reused_pairs: int = 0

    def add_reused_pairs(self, count: int) -> None:
        self.reused_pairs += count

    def append(self, directory: Path, ended_ns: int, outcome: str) -> None:
        acquire_ms = None
        hold_ms = None
        if self.acquire_started_ns is not None:
            acquired_or_failed = self.acquired_ns if self.acquired_ns is not None else ended_ns
            acquire_ms = _elapsed_ms(self.acquire_started_ns, acquired_or_failed)
        if self.acquired_ns is not None:
            hold_ms = _elapsed_ms(self.acquired_ns, ended_ns)
        record = {
            "completed_at_ms": time.time_ns() // 1_000_000,
            "outcome": outcome,
            "lock_acquire_ms": acquire_ms,
            "lock_hold_ms": hold_ms,
            "merge_ms": _elapsed_ms(self.started_ns, ended_ns),
            "cross_encoder_prepared_pairs": self.prepared_pairs,
            "cross_encoder_reused_pairs": self.reused_pairs,
            "cross_encoder_unused_pairs": self.prepared_pairs - self.reused_pairs,
        }
        try:
            # Separate files keep independent processes from sharing a writer.
            with _append_lock:
                directory.mkdir(parents=True, exist_ok=True)
                with (directory / f"merge-timing-{os.getpid()}.jsonl").open("a", encoding="utf-8") as log:
                    log.write(json.dumps(record, separators=(",", ":")) + "\n")
        except OSError as exc:
            _log.warning("merge.timing_write_failed", extra={"error_type": type(exc).__name__})


def _elapsed_ms(start_ns: int, end_ns: int) -> float:
    return round((end_ns - start_ns) / 1_000_000, 3)
