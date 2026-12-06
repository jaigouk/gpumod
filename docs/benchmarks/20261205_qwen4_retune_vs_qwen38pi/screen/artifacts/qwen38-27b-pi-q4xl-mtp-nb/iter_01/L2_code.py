import time
from typing import Callable, Dict, Any


class JobQueue:
    def __init__(self):
        self._jobs: Dict[str, dict] = {}
        self._retry_counts: Dict[str, int] = {}
        self._recorded_delays: Dict[str, list] = {}

    def add_job(self, job_id: str, data: dict) -> None:
        self._jobs[job_id] = data
        self._retry_counts[job_id] = 0
        self._recorded_delays[job_id] = []

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self._jobs:
            raise ValueError(f"Job '{job_id}' not found")

        data = self._jobs[job_id]
        max_attempts = 4
        backoff_delays = [1, 2, 4]

        for attempt in range(max_attempts):
            try:
                processor(data)
                return True
            except Exception:
                if attempt < max_attempts - 1:
                    delay = backoff_delays[attempt]
                    self._recorded_delays[job_id].append(delay)
                    self._retry_counts[job_id] += 1
                # Do not actually sleep; just record the delay

        return False