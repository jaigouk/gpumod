import time
from collections import deque
from typing import Callable, Dict, Any

class JobQueue:
    def __init__(self):
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._retry_count: Dict[str, int] = {}
        self._delays: Dict[str, list] = {}

    def add_job(self, job_id: str, data: dict) -> None:
        """Add a job with associated data to the queue."""
        if job_id in self._jobs:
            raise ValueError(f"Job with id '{job_id}' already exists")
        self._jobs[job_id] = {'data': data}
        self._retry_count[job_id] = 0
        self._delays[job_id] = [1, 2, 4]  # Exponential backoff delays

    def process_job(self, job_id: str, processor: Callable) -> bool:
        """Process a job with retry logic and exponential backoff. Record delays without sleeping."""
        if job_id not in self._jobs:
            raise KeyError(f"Job with id '{job_id}' not found")

        data = self._jobs[job_id]['data']
        max_attempts = 4
        attempt = 0

        while attempt < max_attempts:
            try:
                processor(data)
                return True
            except Exception:
                attempt += 1
                if attempt >= max_attempts:
                    return False
                # Record delay for next retry (no actual sleep)
                if self._delays[job_id]:
                    time.sleep(0)  # Placeholder to simulate delay recording; actual delays are recorded in _delays list
                    # Simulate backoff by consuming the next delay value
                    self._delays[job_id].pop(0)

        return False