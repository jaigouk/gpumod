from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional


class JobQueue:
    """In-memory job queue with bounded, exponentially backed-off retries.

    Delays are computed and recorded as data; the queue never blocks.
    """

    MAX_ATTEMPTS = 4          # 1 initial attempt + 3 retries
    BASE_DELAY = 1.0          # seconds: 1, 2, 4

    def __init__(self, sleeper: Optional[Callable[[float], Any]] = None) -> None:
        self._jobs: Dict[str, dict] = {}
        self._retry_counts: Dict[str, int] = {}
        self._delays: Dict[str, List[float]] = {}
        self._errors: Dict[str, BaseException] = {}
        # By default nothing is slept; inject a fake sleeper in tests if wanted.
        self._sleeper = sleeper

    # ------------------------------------------------------------------ setup

    def add_job(self, job_id: str, data: dict) -> None:
        self._jobs[job_id] = data
        self._retry_counts.setdefault(job_id, 0)
        self._delays.setdefault(job_id, [])
        self._errors.pop(job_id, None)

    # ---------------------------------------------------------------- helpers

    def get_data(self, job_id: str) -> dict:
        return self._jobs[job_id]

    def retry_count(self, job_id: str) -> int:
        """Number of retries performed for this job (max 3)."""
        return self._retry_counts.get(job_id, 0)

    def delays(self, job_id: str) -> List[float]:
        """Recorded backoff delays for this job, e.g. [1.0, 2.0, 4.0]."""
        return list(self._delays.get(job_id, []))

    def last_error(self, job_id: str) -> Optional[BaseException]:
        return self._errors.get(job_id)

    def backoff_delay(self, attempt: int) -> float:
        """Delay before retrying after the given 1-based attempt: 1, 2, 4 ..."""
        return self.BASE_DELAY * (2 ** (attempt - 1))

    # ---------------------------------------------------------------- processing

    def process_job(self, job_id: str, processor: Callable[[dict], Any]) -> bool:
        """Run `processor(data)` for `job_id`, retrying failures with backoff.

        Returns True on the first successful attempt, False if all
        MAX_ATTEMPTS attempts raise.
        """
        if job_id not in self._jobs:
            raise KeyError(f"unknown job_id: {job_id!r}")

        data = self._jobs[job_id]
        self._retry_counts[job_id] = 0
        self._delays[job_id] = []
        self._errors.pop(job_id, None)

        for attempt in range(1, self.MAX_ATTEMPTS + 1):
            try:
                processor(data)
            except Exception as exc:
                self._errors[job_id] = exc
                if attempt == self.MAX_ATTEMPTS:
                    self._retry_counts[job_id] = self.MAX_ATTEMPTS - 1
                    return False
                delay = self.backoff_delay(attempt)
                self._delays[job_id].append(delay)
                self._retry_counts[job_id] = attempt
                if self._sleeper is not None:
                    self._sleeper(delay)
            else:
                return True

        return False