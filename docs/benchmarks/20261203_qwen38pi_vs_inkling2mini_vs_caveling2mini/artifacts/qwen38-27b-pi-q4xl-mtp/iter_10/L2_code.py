import time
from typing import Callable, Dict, Any


class JobQueue:
    def __init__(self):
        self._jobs: Dict[str, dict] = {}
        self._retry_counts: Dict[str, int] = {}
        self._recorded_delays: Dict[str, list] = {}

    def add_job(self, job_id: str, data: dict) -> None:
        """Add a job to the queue."""
        self._jobs[job_id] = data
        self._retry_counts[job_id] = 0
        self._recorded_delays[job_id] = []

    def process_job(self, job_id: str, processor: Callable) -> bool:
        """Process a job with retry logic.

        Args:
            job_id: The ID of the job to process.
            processor: A callable that takes the job data dict and processes it.

        Returns:
            True if the job was processed successfully, False if all attempts failed.
        """
        if job_id not in self._jobs:
            raise ValueError(f"Job with id '{job_id}' not found in queue")

        data = self._jobs[job_id]
        max_attempts = 4
        attempt = 0

        while attempt < max_attempts:
            try:
                processor(data)
                return True
            except Exception:
                attempt += 1
                if attempt < max_attempts:
                    # Record the backoff delay without actually sleeping
                    delay = 2 ** (attempt - 1)  # 1s, 2s, 4s
                    self._recorded_delays[job_id].append(delay)
                    self._retry_counts[job_id] = attempt

        return False