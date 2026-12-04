import time
from typing import Callable, Any


class JobQueue:
    def __init__(self):
        self._jobs = {}
        self._retry_counts = {}
        self._recorded_delays = []

    def add_job(self, job_id: str, data: dict) -> None:
        self._jobs[job_id] = data
        self._retry_counts[job_id] = 0

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self._jobs:
            raise KeyError(f"Job '{job_id}' not found in queue")

        data = self._jobs[job_id]
        max_attempts = 4
        attempts = 0
        delays = [1, 2, 4]

        for attempt in range(max_attempts):
            attempts += 1
            try:
                processor(data)
                return True
            except Exception:
                if attempt < max_attempts - 1:
                    delay = delays[attempt]
                    self._recorded_delays.append(delay)
                    # Do not actually sleep, just record the delay

        return False