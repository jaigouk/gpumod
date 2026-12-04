import time
from typing import Callable, Any


class JobQueue:
    def __init__(self):
        self._jobs = {}
        self._retry_counts = {}
        self._backoff_delays = []

    def add_job(self, job_id: str, data: dict) -> None:
        """Add a job to the queue."""
        self._jobs[job_id] = data
        if job_id not in self._retry_counts:
            self._retry_counts[job_id] = 0

    def process_job(self, job_id: str, processor: Callable) -> bool:
        """
        Process a job with retry logic.

        Args:
            job_id: The ID of the job to process.
            processor: A callable that processes the job data.

        Returns:
            True if the job was processed successfully on any attempt,
            False if all 4 attempts (initial + 3 retries) raised exceptions.
        """
        if job_id not in self._jobs:
            raise KeyError(f"Job with ID '{job_id}' not found in queue")

        data = self._jobs[job_id]

        # Maximum 4 total attempts: initial + 3 retries
        max_attempts = 4
        delays = [1, 2, 4]  # Exponential backoff delays for retries

        for attempt in range(max_attempts):
            try:
                processor(data)
                # Success on this attempt
                return True
            except Exception:
                if attempt < max_attempts - 1:
                    # Record the backoff delay (do not actually sleep)
                    delay = delays[attempt]
                    self._backoff_delays.append(delay)
                    self._retry_counts[job_id] += 1
                    # Do NOT actually sleep — just record the delay

        # All attempts failed
        return False

    def get_retry_count(self, job_id: str) -> int:
        """Get the retry count for a specific job."""
        return self._retry_counts.get(job_id, 0)

    def get_backoff_delays(self) -> list:
        """Get all recorded backoff delays."""
        return self._backoff_delays.copy()