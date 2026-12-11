import time
from typing import Callable, Any, Dict, List, Optional


class JobQueue:
    def __init__(self):
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._retry_counts: Dict[str, int] = {}
        self._recorded_delays: Dict[str, List[float]] = {}

    def add_job(self, job_id: str, data: Dict[str, Any]) -> None:
        """Add a job to the queue with given data."""
        self._jobs[job_id] = data
        if job_id not in self._retry_counts:
            self._retry_counts[job_id] = 0
        if job_id not in self._recorded_delays:
            self._recorded_delays[job_id] = []

    def process_job(self, job_id: str, processor: Callable) -> bool:
        """Process a job with retry logic. Returns True on success, False if all attempts fail."""
        if job_id not in self._jobs:
            raise KeyError(f"Job {job_id} not found")

        data = self._jobs[job_id]
        max_attempts = 4  # initial + 3 retries
        backoff_delays = [1.0, 2.0, 4.0]  # exponential backoff delays

        for attempt in range(max_attempts):
            try:
                processor(data)
                return True
            except Exception:
                if attempt < max_attempts - 1:
                    # Record the delay without actually sleeping
                    delay = backoff_delays[attempt]
                    self._recorded_delays[job_id].append(delay)
                    self._retry_counts[job_id] = attempt + 1
                else:
                    # All attempts failed
                    self._retry_counts[job_id] = max_attempts - 1
        return False

    def get_retry_count(self, job_id: str) -> int:
        """Get the number of retries for a given job."""
        return self._retry_counts.get(job_id, 0)

    def get_recorded_delays(self, job_id: str) -> List[float]:
        """Get the list of recorded backoff delays for a given job."""
        return self._recorded_delays.get(job_id, [])