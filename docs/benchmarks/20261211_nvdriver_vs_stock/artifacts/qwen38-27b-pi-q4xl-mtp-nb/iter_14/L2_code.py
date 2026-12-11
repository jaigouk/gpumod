import time
from typing import Callable, Any


class JobQueue:
    def __init__(self):
        self._jobs = {}
        self._retry_counts = {}
        self._delays_recorded = []

    def add_job(self, job_id: str, data: dict) -> None:
        """Add a job to the queue."""
        self._jobs[job_id] = data
        if job_id not in self._retry_counts:
            self._retry_counts[job_id] = 0

    def process_job(self, job_id: str, processor: Callable) -> bool:
        """Process a job with retry logic.

        Args:
            job_id: The ID of the job to process.
            processor: A callable that takes the job data and processes it.

        Returns:
            True if the job was processed successfully, False otherwise.
        """
        if job_id not in self._jobs:
            raise ValueError(f"Job {job_id} not found in queue")

        data = self._jobs[job_id]
        max_attempts = 4
        attempt = 0

        while attempt < max_attempts:
            try:
                processor(data)
                return True
            except Exception:
                if attempt < max_attempts - 1:
                    # Record the delay (exponential backoff: 1s, 2s, 4s)
                    delay = 2 ** attempt  # 1, 2, 4 for attempts 0, 1, 2
                    self._delays_recorded.append(delay)
                    self._retry_counts[job_id] = attempt + 1
                else:
                    self._retry_counts[job_id] = max_attempts - 1
            attempt += 1

        return False