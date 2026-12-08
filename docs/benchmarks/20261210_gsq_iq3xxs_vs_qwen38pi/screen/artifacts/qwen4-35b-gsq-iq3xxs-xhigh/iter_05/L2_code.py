from __future__ import annotations

import time
from typing import Any, Callable, Dict, List

DEFAULT_MAX_ATTEMPTS = 4
DEFAULT_BASE_DELAY = 1.0


class JobQueue:
    """Minimal in-memory job queue with bounded, non-blocking retry logic."""

    def __init__(
        self,
        max_attempts: int = DEFAULT_MAX_ATTEMPTS,
        base_delay: float = DEFAULT_BASE_DELAY,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        if base_delay < 0:
            raise ValueError("base_delay must be >= 0")

        self._jobs: Dict[str, dict] = {}
        self._order: List[str] = []
        self._max_attempts = max_attempts
        self._base_delay = base_delay
        self._clock = clock

        self.attempt_counts: Dict[str, int] = {}
        self.retry_delays: Dict[str, List[float]] = {}
        self.results: Dict[str, bool] = {}
        self.last_errors: Dict[str, BaseException] = {}

    # ---------------------------------------------------------------- queue

    def add_job(self, job_id: str, data: dict) -> None:
        if job_id in self._jobs:
            raise KeyError(f"job already exists: {job_id!r}")
        self._jobs[job_id] = dict(data)
        self._order.append(job_id)
        self.attempt_counts[job_id] = 0
        self.retry_delays[job_id] = []

    def get_data(self, job_id: str) -> dict:
        return dict(self._jobs[job_id])

    def job_ids(self) -> List[str]:
        return list(self._order)

    def __len__(self) -> int:
        return len(self._jobs)

    def __contains__(self, job_id: str) -> bool:
        return job_id in self._jobs

    # --------------------------------------------------------------- retry

    def backoff_delays(self) -> List[float]:
        """Exponential backoff schedule: one delay per retry (1s, 2s, 4s)."""
        return [self._base_delay * (2 ** i) for i in range(self._max_attempts - 1)]

    def retry_count(self, job_id: str) -> int:
        return self.attempt_counts.get(job_id, 0)

    def scheduled_delays(self, job_id: str) -> List[float]:
        return list(self.retry_delays.get(job_id, []))

    def process_job(self, job_id: str, processor: Callable[[dict], Any]) -> bool:
        """Run processor(data) with up to `max_attempts` total attempts.

        Delays are recorded as data, never slept on.
        """
        if job_id not in self._jobs:
            raise KeyError(f"unknown job: {job_id!r}")

        data = self._jobs[job_id]
        delays = self.backoff_delays()

        self.attempt_counts[job_id] = 0
        self.retry_delays[job_id] = []

        for attempt in range(1, self._max_attempts + 1):
            self.attempt_counts[job_id] = attempt
            try:
                processor(data)
            except Exception as exc:  # noqa: BLE001 - retry on any failure
                self.last_errors[job_id] = exc
                if attempt < self._max_attempts:
                    self.retry_delays[job_id].append(delays[attempt - 1])
                continue

            self.results[job_id] = True
            self.last_errors.pop(job_id, None)
            return True

        self.results[job_id] = False
        return False