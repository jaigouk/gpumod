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
        if job_id not in self._retry_counts:
            self._retry_counts[job_id] = 0
        if job_id not in self._recorded_delays:
            self._recorded_delays[job_id] = []

    def process_job(self, job_id: str, processor: Callable) -> bool:
        """
        Process a job with retry logic.

        Args:
            job_id: The ID of the job to process.
            processor: A callable that takes the job data and processes it.

        Returns:
            True if the job was processed successfully on any attempt,
            False if all 4 attempts raised exceptions.
        """
        if job_id not in self._jobs:
            raise ValueError(f"Job with id '{job_id}' not found in queue")

        data = self._jobs[job_id]
        max_attempts = 4

        for attempt in range(max_attempts):
            try:
                processor(data)
                return True
            except Exception:
                if attempt < max_attempts - 1:
                    # Record the delay without actually sleeping
                    delay = 2 ** attempt  # 1s, 2s, 4s for attempts 0, 1, 2
                    self._recorded_delays[job_id].append(delay)
                    self._retry_counts[job_id] = attempt + 1

        return False

    def get_retry_count(self, job_id: str) -> int:
        """Get the retry count for a specific job."""
        return self._retry_counts.get(job_id, 0)

    def get_recorded_delays(self, job_id: str) -> list:
        """Get the recorded delays for a specific job."""
        return self._recorded_delays.get(job_id, [])