import time
from typing import Callable, Any


class JobQueue:
    def __init__(self):
        self._jobs = {}
        self._retry_counts = {}
        self._backoff_delays = []

    def add_job(self, job_id: str, data: dict) -> None:
        self._jobs[job_id] = data
        self._retry_counts[job_id] = 0
        if job_id not in self._backoff_delays:
            self._backoff_delays.append(job_id)

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self._jobs:
            raise KeyError(f"Job {job_id} not found")

        data = self._jobs[job_id]
        max_attempts = 4
        delays = [1, 2, 4]

        for attempt in range(max_attempts):
            try:
                processor(data)
                return True
            except Exception:
                if attempt < max_attempts - 1:
                    delay = delays[attempt]
                    # Record the delay instead of actually sleeping
                    self._record_delay(job_id, delay)
                    continue
                else:
                    return False

    def _record_delay(self, job_id: str, delay: float) -> None:
        if not hasattr(self, '_delays_recorded'):
            self._delays_recorded = {}
        if job_id not in self._delays_recorded:
            self._delays_recorded[job_id] = []
        self._delays_recorded[job_id].append(delay)