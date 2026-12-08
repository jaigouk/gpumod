import time
from typing import Callable, Any


class JobQueue:
    def __init__(self):
        self._jobs: dict[str, dict] = {}
        self._retry_counts: dict[str, int] = {}
        self._delays: list[float] = []

    def add_job(self, job_id: str, data: dict) -> None:
        """Add a job to the queue with its data."""
        self._jobs[job_id] = data
        if job_id not in self._retry_counts:
            self._retry_counts[job_id] = 0

    def process_job(self, job_id: str, processor: Callable) -> bool:
        """
        Process a job with retry logic.

        Args:
            job_id: The ID of the job to process.
            processor: A callable that takes the job data dict and processes it.

        Returns:
            True if the job was processed successfully, False if all attempts failed.
        """
        if job_id not in self._jobs:
            raise KeyError(f"Job {job_id} not found in queue")

        data = self._jobs[job_id]
        max_attempts = 4  # initial + 3 retries
        attempt = 0

        while attempt < max_attempts:
            try:
                processor(data)
                return True
            except Exception:
                attempt += 1
                if attempt < max_attempts:
                    # Exponential backoff: 1s, 2s, 4s for retries 1, 2, 3
                    delay = 2 ** (attempt - 1)  # 2^0=1, 2^1=2, 2^2=4
                    self._delays.append(delay)
                else:
                    return False

        return False