"""Job queue with bounded retries, exponential backoff (recorded, not slept)."""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

Data = Dict[str, Any]
Processor = Callable[[Data], Any]


class JobQueue:
    """Queue of jobs; each job keeps its retry count and backoff schedule."""

    MAX_ATTEMPTS = 4          # initial attempt + 3 retries
    BASE_DELAY = 1.0          # first backoff delay, in seconds
    BACKOFF_FACTOR = 2        # exponential multiplier

    def __init__(self) -> None:
        self._jobs: Dict[str, Data] = {}
        self._retry_counts: Dict[str, int] = {}
        self._delays: Dict[str, List[float]] = {}
        self._results: Dict[str, Optional[bool]] = {}

    # ------------------------------------------------------------------ setup
    def add_job(self, job_id: str, data: Data) -> None:
        self._jobs[job_id] = dict(data)
        self._retry_counts[job_id] = 0
        self._delays[job_id] = []
        self._results[job_id] = None

    def has_job(self, job_id: str) -> bool:
        return job_id in self._jobs

    def get_data(self, job_id: str) -> Data:
        return self._jobs[job_id]

    # -------------------------------------------------------------- metrics
    def retry_count(self, job_id: str) -> int:
        return self._retry_counts[job_id]

    def backoff_delays(self, job_id: str) -> List[float]:
        return list(self._delays[job_id])

    def last_result(self, job_id: str) -> Optional[bool]:
        return self._results[job_id]

    # -------------------------------------------------------------- running
    def process_job(self, job_id: str, processor: Processor) -> bool:
        """Run `processor` on the job's data.

        Returns True on the first successful attempt, False if all
        MAX_ATTEMPTS attempts raise. Backoff delays (1s, 2s, 4s) are
        recorded on the job instead of slept.
        """
        if job_id not in self._jobs:
            raise KeyError(f"unknown job: {job_id!r}")

        data = self._jobs[job_id]
        self._retry_counts[job_id] = 0
        self._delays[job_id] = []

        for attempt in range(1, self.MAX_ATTEMPTS + 1):
            try:
                processor(data)
            except Exception:
                if attempt < self.MAX_ATTEMPTS:
                    self._retry_counts[job_id] = attempt
                    self._delays[job_id].append(
                        self.BASE_DELAY * (self.BACKOFF_FACTOR ** (attempt - 1))
                    )
                    continue
                self._results[job_id] = False
                return False

            self._results[job_id] = True
            return True

        return False