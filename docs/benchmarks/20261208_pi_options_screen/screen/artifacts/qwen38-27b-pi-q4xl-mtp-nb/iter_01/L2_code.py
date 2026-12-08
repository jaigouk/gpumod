import time
from typing import Any, Callable, Dict, Optional


class JobQueue:
    def __init__(self):
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._retry_counts: Dict[str, int] = {}
        self._delays_recorded: Dict[str, list] = {}

    def add_job(self, job_id: str, data: Dict[str, Any]) -> None:
        """Add a job to the queue."""
        self._jobs[job_id] = data
        self._retry_counts[job_id] = 0
        self._delays_recorded[job_id] = []

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        """Get the data for a job."""
        return self._jobs.get(job_id)

    def get_retry_count(self, job_id: str) -> int:
        """Get the retry count for a job."""
        return self._retry_counts.get(job_id, 0)

    def get_delays_recorded(self, job_id: str) -> list:
        """Get the recorded delays for a job."""
        return self._delays_recorded.get(job_id, [])

    def process_job(self, job_id: str, processor: Callable) -> bool:
        """
        Process a job with retry logic.

        Makes up to 4 total attempts (initial + 3 retries).
        Uses exponential backoff with delays of 1s, 2s, 4s (recorded, not actually slept).
        Returns True on first successful attempt, False if all 4 attempts raise.
        """
        if job_id not in self._jobs:
            raise ValueError(f"Job {job_id} not found")

        data = self._jobs[job_id]
        max_attempts = 4
        delays = [1, 2, 4]

        for attempt in range(max_attempts):
            try:
                processor(data)
                return True
            except Exception:
                if attempt < max_attempts - 1:
                    # Record the delay (do not actually sleep)
                    self._delays_recorded[job_id].append(delays[attempt])
                    self._retry_counts[job_id] = attempt + 1

        return False