import time
from collections import defaultdict
from typing import Any, Callable, Dict, List, Optional


class JobQueue:
    """In-memory job queue with retry support."""

    MAX_ATTEMPTS = 4          # initial attempt + 3 retries
    BACKOFF_DELAYS = (1, 2, 4)  # exponential backoff, in seconds

    def __init__(self):
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._attempt_counts: Dict[str, int] = defaultdict(int)
        self._retry_counts: Dict[str, int] = defaultdict(int)
        self._backoff_delays: Dict[str, List[float]] = defaultdict(list)
        self._results: Dict[str, bool] = {}

    # ------------------------------------------------------------------ #

    def add_job(self, job_id: str, data: Dict[str, Any]) -> None:
        """Queue a job, resetting any prior retry state for that id."""
        self._jobs[job_id] = data
        self._attempt_counts.pop(job_id, None)
        self._retry_counts.pop(job_id, None)
        self._backoff_delays.pop(job_id, None)
        self._results.pop(job_id, None)

    def get_job_data(self, job_id: str) -> Optional[Dict[str, Any]]:
        return self._jobs.get(job_id)

    # ------------------------------------------------------------------ #

    def retry_count(self, job_id: str) -> int:
        """Number of retries performed for `job_id`."""
        return self._retry_counts.get(job_id, 0)

    def attempt_count(self, job_id: str) -> int:
        """Total attempts made for `job_id` (including the first one)."""
        return self._attempt_counts.get(job_id, 0)

    def backoff_delays(self, job_id: str) -> List[float]:
        """Backoff delays that *would* have been slept, in seconds."""
        return list(self._backoff_delays.get(job_id, []))

    def last_result(self, job_id: str) -> Optional[bool]:
        return self._results.get(job_id)

    # ------------------------------------------------------------------ #

    def process_job(self, job_id: str, processor: Callable) -> bool:
        """
        Run `processor(data)` for the queued job, retrying on any exception.

        - Up to MAX_ATTEMPTS (4) total attempts: 1 initial + 3 retries.
        - Retries are backoff-scheduled at 1s, 2s, 4s; the sleeps are
          recorded rather than executed.
        - Returns True on the first attempt that does not raise,
          False if every attempt raises.
        """
        if job_id not in self._jobs:
            raise KeyError(f"unknown job_id: {job_id!r}")

        data = self._jobs[job_id]

        for attempt in range(self.MAX_ATTEMPTS):
            self._attempt_counts[job_id] += 1

            try:
                processor(data)
            except Exception:
                if attempt == self.MAX_ATTEMPTS - 1:
                    # Out of attempts: report failure, schedule no delay.
                    self._retry_counts[job_id] += 1
                    self._results[job_id] = False
                    return False

                delay = self.BACKOFF_DELAYS[attempt]
                self._retry_counts[job_id] += 1
                self._backoff_delays[job_id].append(delay)
                # Recorded, not executed:  time.sleep(delay)
                continue
            else:
                self._results[job_id] = True
                return True

        return False