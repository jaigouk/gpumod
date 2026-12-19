"""Job queue with bounded, exponential-backoff retries.

Standard library only.  Delays are *recorded*, never slept on.
"""

from __future__ import annotations

import threading
from typing import Any, Callable, Dict, List, Optional


class JobNotFoundError(KeyError):
    """Raised when a job_id is not present in the queue."""


class JobQueue:
    """Minimal ordered job queue that supports retrying failed jobs."""

    MAX_ATTEMPTS = 4          # 1 initial attempt + 3 retries
    BACKOFF_BASE = 1.0        # seconds -> delays of 1, 2, 4

    def __init__(
        self,
        max_attempts: int = MAX_ATTEMPTS,
        backoff_base: float = BACKOFF_BASE,
        sleeper: Optional[Callable[[float], None]] = None,
    ) -> None:
        # `sleeper` is an optional hook for tests; when it is None the
        # queue never blocks, it only records the delays it would have used.
        self.max_attempts = max(1, int(max_attempts))
        self.backoff_base = float(backoff_base)
        self._sleeper = sleeper
        self._jobs: Dict[str, Any] = {}
        self._retry_counts: Dict[str, int] = {}
        self._retry_delays: Dict[str, List[float]] = {}
        self._lock = threading.RLock()

    # ---------------------------------------------------------------- queue

    def add_job(self, job_id: str, data: Any) -> None:
        with self._lock:
            self._jobs[job_id] = data
            self._retry_counts[job_id] = 0
            self._retry_delays[job_id] = []

    def get_job(self, job_id: str) -> Any:
        with self._lock:
            try:
                return self._jobs[job_id]
            except KeyError:
                raise JobNotFoundError(job_id) from None

    def remove_job(self, job_id: str) -> Any:
        with self._lock:
            data = self._jobs.pop(job_id)
            self._retry_counts.pop(job_id, None)
            self._retry_delays.pop(job_id, None)
            return data

    def __contains__(self, job_id: str) -> bool:
        return job_id in self._jobs

    def __len__(self) -> int:
        return len(self._jobs)

    # --------------------------------------------------------------- retry

    def backoff_delay(self, retries_done: int) -> float:
        """Exponential backoff: 1s, 2s, 4s for retries_done 0, 1, 2."""
        return self.backoff_base * (2 ** retries_done)

    def retry_count(self, job_id: str) -> int:
        with self._lock:
            return self._retry_counts.get(job_id, 0)

    def retry_delays(self, job_id: str) -> List[float]:
        with self._lock:
            return list(self._retry_delays.get(job_id, []))

    def stats(self, job_id: str) -> Dict[str, Any]:
        with self._lock:
            return {
                "retry_count": self._retry_counts.get(job_id, 0),
                "retry_delays": list(self._retry_delays.get(job_id, [])),
            }

    def _record_delay(self, job_id: str, delay: float) -> None:
        with self._lock:
            self._retry_delays.setdefault(job_id, []).append(delay)
            self._retry_counts[job_id] = self._retry_counts.get(job_id, 0) + 1
            if self._sleeper is not None:
                self._sleeper(delay)

    def process_job(self, job_id: str, processor: Callable[[Any], Any]) -> bool:
        """Run `processor(data)` for `job_id`, retrying failures with backoff.

        Returns True as soon as one attempt succeeds, False if every one of
        the `max_attempts` attempts raises.
        """
        data = self.get_job(job_id)

        with self._lock:
            self._retry_counts[job_id] = 0
            self._retry_delays[job_id] = []

        for attempt in range(self.max_attempts):
            try:
                processor(data)
                return True
            except Exception:
                if attempt + 1 >= self.max_attempts:
                    return False
                self._record_delay(job_id, self.backoff_delay(attempt))

        return False