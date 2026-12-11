import time
from typing import Callable, Dict, Any


class JobQueue:
    def __init__(self):
        self._jobs: Dict[str, dict] = {}
        self._retry_counts: Dict[str, int] = {}
        self._backoff_delays: list[float] = [1.0, 2.0, 4.0]

    def add_job(self, job_id: str, data: dict) -> None:
        self._jobs[job_id] = data
        self._retry_counts[job_id] = 0

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self._jobs:
            raise ValueError(f"Job {job_id} not found")

        data = self._jobs[job_id]
        max_attempts = 4
        retry_count = 0

        for attempt in range(max_attempts):
            try:
                processor(data)
                return True
            except Exception:
                if attempt < max_attempts - 1:
                    # Record the backoff delay (do not actually sleep)
                    self._retry_counts[job_id] = retry_count + 1
                    # Store the delay as data for tracking purposes
                    if not hasattr(self, '_recorded_delays'):
                        self._recorded_delays: Dict[str, list[float]] = {}
                    if job_id not in self._recorded_delays:
                        self._recorded_delays[job_id] = []
                    self._recorded_delays[job_id].append(self._backoff_delays[retry_count])
                    retry_count += 1

        return False