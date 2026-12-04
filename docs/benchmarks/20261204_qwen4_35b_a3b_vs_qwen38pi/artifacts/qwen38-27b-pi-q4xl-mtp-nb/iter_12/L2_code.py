import time
from typing import Callable, Dict, Any


class JobQueue:
    def __init__(self):
        self._jobs: Dict[str, dict] = {}
        self._retry_counts: Dict[str, int] = {}
        self._delays_recorded: Dict[str, list] = {}

    def add_job(self, job_id: str, data: dict) -> None:
        """Add a job to the queue."""
        self._jobs[job_id] = data
        self._retry_counts[job_id] = 0
        self._delays_recorded[job_id] = []

    def process_job(self, job_id: str, processor: Callable) -> bool:
        """Process a job with retry logic.

        Makes up to 4 total attempts (initial + 3 retries).
        Uses exponential backoff delays of 1s, 2s, 4s (recorded, not actually slept).
        Returns True on first successful attempt, False if all 4 attempts raise.
        """
        if job_id not in self._jobs:
            return False

        data = self._jobs[job_id]
        max_attempts = 4
        backoff_delays = [1, 2, 4]

        for attempt in range(max_attempts):
            try:
                processor(data)
                # Success on this attempt
                return True
            except Exception:
                if attempt < max_attempts - 1:
                    # Record the delay (do not actually sleep)
                    delay = backoff_delays[attempt]
                    self._delays_recorded[job_id].append(delay)
                    self._retry_counts[job_id] += 1
                else:
                    # All attempts exhausted
                    return False

        return False