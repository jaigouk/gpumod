import time
from typing import Callable, Dict, Any


class JobQueue:
    def __init__(self):
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._retry_counts: Dict[str, int] = {}
        self._recorded_delays: Dict[str, list] = {}

    def add_job(self, job_id: str, data: dict) -> None:
        """Add a job to the queue."""
        self._jobs[job_id] = data
        if job_id not in self._retry_counts:
            self._retry_counts[job_id] = 0
        if job_id not in self._recorded_delays:
            self._recorded_delays[job_id] = []

    def process_job(self, job_id: str, processor: Callable) -> bool:
        """Process a job with retry logic.

        Args:
            job_id: The ID of the job to process.
            processor: A callable that processes the job data.

        Returns:
            True if the job was processed successfully on any attempt,
            False if all attempts raised exceptions.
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
                    self._recorded_delays[job_id].append(delay)
                    self._retry_counts[job_id] += 1
                else:
                    # All attempts exhausted
                    return False

        return False