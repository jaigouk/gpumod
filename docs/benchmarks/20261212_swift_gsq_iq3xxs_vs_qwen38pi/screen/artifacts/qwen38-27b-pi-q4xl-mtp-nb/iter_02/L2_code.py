import time
from typing import Any, Callable, Dict


class JobQueue:
    def __init__(self):
        self._jobs: Dict[str, Any] = {}
        self._retry_counts: Dict[str, int] = {}
        self._backoff_delays: Dict[str, list] = {}

    def add_job(self, job_id: str, data: Any) -> None:
        """Add a job to the queue."""
        self._jobs[job_id] = data
        if job_id not in self._retry_counts:
            self._retry_counts[job_id] = 0
        if job_id not in self._backoff_delays:
            self._backoff_delays[job_id] = []

    def process_job(self, job_id: str, processor: Callable) -> bool:
        """Process a job with retry logic.

        Makes up to 4 total attempts (initial + 3 retries).
        Uses exponential backoff delays of 1s, 2s, 4s (recorded, not actually slept).
        Returns True on first successful attempt, False if all 4 attempts raise.
        """
        if job_id not in self._jobs:
            raise ValueError(f"Job with id '{job_id}' not found")

        data = self._jobs[job_id]
        max_attempts = 4
        delays = [1, 2, 4]  # exponential backoff delays

        for attempt in range(max_attempts):
            try:
                processor(data)
                return True
            except Exception:
                if attempt < max_attempts - 1:
                    delay = delays[attempt]
                    self._backoff_delays[job_id].append(delay)
                    self._retry_counts[job_id] += 1
                    # Do NOT actually sleep — record the delays as data.
        return False

    def get_retry_count(self, job_id: str) -> int:
        """Get the retry count for a job."""
        return self._retry_counts.get(job_id, 0)

    def get_backoff_delays(self, job_id: str) -> list:
        """Get the recorded backoff delays for a job."""
        return self._backoff_delays.get(job_id, [])