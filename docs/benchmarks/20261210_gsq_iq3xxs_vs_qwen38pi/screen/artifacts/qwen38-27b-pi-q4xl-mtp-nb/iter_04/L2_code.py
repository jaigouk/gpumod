import time
from typing import Any, Callable


class JobQueue:
    def __init__(self):
        self._jobs: dict[str, dict] = {}
        self._retry_counts: dict[str, int] = {}
        self._recorded_delays: dict[str, list[float]] = {}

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
            processor: A callable that takes the job data and processes it.

        Returns:
            True if the job was processed successfully on any attempt,
            False if all attempts failed.
        """
        if job_id not in self._jobs:
            raise ValueError(f"Job with ID '{job_id}' not found in queue.")

        data = self._jobs[job_id]
        max_attempts = 4
        delays = [1, 2, 4]  # Exponential backoff delays

        for attempt in range(max_attempts):
            try:
                processor(data)
                return True
            except Exception:
                if attempt < max_attempts - 1:
                    # Record the delay without actually sleeping
                    self._recorded_delays[job_id].append(delays[attempt])
                    self._retry_counts[job_id] += 1
                else:
                    # All attempts exhausted
                    return False

        return False