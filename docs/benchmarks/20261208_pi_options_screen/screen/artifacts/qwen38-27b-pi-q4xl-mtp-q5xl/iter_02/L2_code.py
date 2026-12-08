import time
from typing import Callable, Dict, Any


class JobQueue:
    def __init__(self):
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._retry_counts: Dict[str, int] = {}
        self._recorded_delays: list[float] = []

    def add_job(self, job_id: str, data: Dict[str, Any]) -> None:
        """Add a job to the queue."""
        self._jobs[job_id] = data
        if job_id not in self._retry_counts:
            self._retry_counts[job_id] = 0

    def process_job(self, job_id: str, processor: Callable) -> bool:
        """
        Process a job with retry logic.

        Args:
            job_id: The ID of the job to process.
            processor: A callable that takes the job data and processes it.

        Returns:
            True if the job was processed successfully, False if all attempts failed.
        """
        if job_id not in self._jobs:
            raise ValueError(f"Job {job_id} not found in queue")

        data = self._jobs[job_id]
        max_attempts = 4  # initial + 3 retries
        delays = [1, 2, 4]  # exponential backoff delays in seconds

        for attempt in range(max_attempts):
            try:
                processor(data)
                return True
            except Exception:
                if attempt < max_attempts - 1:
                    # Record the delay (do not actually sleep)
                    self._recorded_delays.append(delays[attempt])
                    self._retry_counts[job_id] = attempt + 1
                else:
                    # All attempts exhausted
                    self._retry_counts[job_id] = max_attempts - 1

        return False