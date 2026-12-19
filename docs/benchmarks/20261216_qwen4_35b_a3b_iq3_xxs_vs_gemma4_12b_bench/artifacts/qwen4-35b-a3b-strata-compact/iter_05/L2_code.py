"""Job queue with bounded, exponential-backoff retries (standard library only)."""

from __future__ import annotations

import threading
from typing import Any, Callable, Dict, List, Optional


class JobQueue:
    """A simple job queue that retries failing processors up to 4 times.

    Delays are never actually slept out; they are recorded so they can be
    inspected/asserted.  An optional ``sleep`` hook may be supplied for
    callers that really want to block (it is not used by default).
    """

    MAX_ATTEMPTS = 4            # 1 initial attempt + 3 retries
    BASE_DELAY = 1.0            # seconds; backoff sequence is 1s, 2s, 4s
    BACKOFF_FACTOR = 2

    def __init__(
        self,
        max_attempts: int = MAX_ATTEMPTS,
        base_delay: float = BASE_DELAY,
        backoff_factor: float = BACKOFF_FACTOR,
        sleep: Optional[Callable[[float], Any]] = None,
    ) -> None:
        self._jobs: Dict[str, Any] = {}
        self._attempts: Dict[str, int] = {}
        self._delays: Dict[str, List[float]] = {}
        self._lock = threading.RLock()
        self._max_attempts = max_attempts
        self._base_delay = base_delay
        self._backoff_factor = backoff_factor
        self._sleep = sleep

    # ------------------------------------------------------------------
    # Queue management
    # ------------------------------------------------------------------
    def add_job(self, job_id: str, data: Any) -> None:
        with self._lock:
            self._jobs[job_id] = data
            self._attempts[job_id] = 0
            self._delays[job_id] = []

    def remove_job(self, job_id: str) -> None:
        with self._lock:
            self._jobs.pop(job_id, None)
            self._attempts.pop(job_id, None)
            self._delays.pop(job_id, None)

    def reset_job(self, job_id: str) -> None:
        with self._lock:
            self._attempts[job_id] = 0
            self._delays[job_id] = []

    def job_ids(self) -> List[str]:
        with self._lock:
            return list(self._jobs)

    # ------------------------------------------------------------------
    # Retry bookkeeping (observable data, no sleeping)
    # ------------------------------------------------------------------
    def attempts(self, job_id: str) -> int:
        with self._lock:
            return self._attempts.get(job_id, 0)

    def retry_count(self, job_id: str) -> int:
        """Number of retries used for ``job_id`` (attempts - 1, floored at 0)."""
        with self._lock:
            return max(0, self._attempts.get(job_id, 0) - 1)

    def delays(self, job_id: str) -> List[float]:
        """Backoff delays recorded for ``job_id`` in seconds."""
        with self._lock:
            return list(self._delays.get(job_id, []))

    # ------------------------------------------------------------------
    # Processing
    # ------------------------------------------------------------------
    def process_job(self, job_id: str, processor: Callable[[Any], Any]) -> bool:
        """Run ``processor(data)`` for ``job_id``, retrying on any exception.

        Makes at most ``max_attempts`` (default 4) total attempts.  Between
        failures, exponential backoff delays of 1s, 2s, 4s are computed and
        recorded (not slept).  Returns True as soon as an attempt succeeds,
        False if every attempt raised.
        """
        with self._lock:
            if job_id not in self._jobs:
                raise KeyError(f"unknown job id: {job_id!r}")
            data = self._jobs[job_id]

        delay = self._base_delay
        for attempt in range(1, self._max_attempts + 1):
            with self._lock:
                self._attempts[job_id] = attempt

            try:
                processor(data)
            except Exception:
                if attempt < self._max_attempts:
                    with self._lock:
                        self._delays[job_id].append(delay)
                    self._pause(delay)
                    delay *= self._backoff_factor
                continue

            return True

        return False

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------
    def _pause(self, delay: float) -> None:
        if self._sleep is not None:
            self._sleep(delay)

    def __repr__(self) -> str:
        with self._lock:
            return (
                f"{type(self).__name__}(jobs={len(self._jobs)}, "
                f"attempts={sum(self._attempts.values())}, "
                f"delays={sum(len(d) for d in self._delays.values())})"
            )