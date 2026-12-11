import time
from typing import Callable, Any


class JobQueue:
    def __init__(self):
        self._jobs = {}
        self._retry_counts = {}
        self._backoff_delays = [1, 2, 4]

    def add_job(self, job_id: str, data: dict) -> None:
        self._jobs[job_id] = data
        if job_id not in self._retry_counts:
            self._retry_counts[job_id] = 0

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self._jobs:
            raise KeyError(f"Job {job_id} not found")

        data = self._jobs[job_id]
        max_attempts = 4
        attempts = 0

        while attempts < max_attempts:
            try:
                processor(data)
                return True
            except Exception:
                attempts += 1
                if attempts >= max_attempts:
                    return False
                # Record the backoff delay (do not actually sleep)
                delay_index = min(attempts - 1, len(self._backoff_delays) - 1)
                delay = self._backoff_delays[delay_index]
                # Track retry count per job
                self._retry_counts[job_id] = attempts
                # Do not actually sleep; just record the delay as data
                # We can store it in a separate structure or just note it
                # Since the requirement says "record the delays as data", we'll store them
                if not hasattr(self, '_delay_records'):
                    self._delay_records = {}
                if job_id not in self._delay_records:
                    self._delay_records[job_id] = []
                self._delay_records[job_id].append(delay)

        return False