import time
from typing import Callable, Dict, Any


class JobQueue:
    def __init__(self):
        self._jobs: Dict[str, dict] = {}
        self._retry_counts: Dict[str, int] = {}
        self._recorded_delays: list = []

    def add_job(self, job_id: str, data: dict) -> None:
        """Add a job to the queue."""
        self._jobs[job_id] = data
        if job_id not in self._retry_counts:
            self._retry_counts[job_id] = 0

    def process_job(self, job_id: str, processor: Callable) -> bool:
        """
        Process a job with retry logic.

        Makes up to 4 total attempts (initial + 3 retries).
        Uses exponential backoff with delays of 1s, 2s, 4s (recorded, not slept).

        Returns True on first successful attempt, False if all 4 attempts raise.
        """
        if job_id not in self._jobs:
            raise ValueError(f"Job '{job_id}' not found in queue")

        data = self._jobs[job_id]
        max_attempts = 4
        delays = [1, 2, 4]  # Exponential backoff delays

        for attempt in range(max_attempts):
            try:
                processor(data)
                return True
            except Exception:
                if attempt < max_attempts - 1:
                    # Record the delay (do not actually sleep)
                    self._recorded_delays.append(delays[attempt])
                    self._retry_counts[job_id] = attempt + 1

        return False

    def get_retry_count(self, job_id: str) -> int:
        """Get the retry count for a specific job."""
        return self._retry_counts.get(job_id, 0)

    def get_recorded_delays(self) -> list:
        """Get all recorded delays (in order they were encountered)."""
        return list(self._recorded_delays)