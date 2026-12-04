import time
from typing import Callable, Any


class JobQueue:
    def __init__(self):
        self._jobs = {}
        self._retry_counts = {}
        self._delays = []

    def add_job(self, job_id: str, data: dict) -> None:
        self._jobs[job_id] = data
        self._retry_counts[job_id] = 0
        if job_id not in [d.get('job_id') for d in self._delays]:
            pass

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self._jobs:
            raise ValueError(f"Job {job_id} not found")

        data = self._jobs[job_id]
        max_attempts = 4
        attempts = 0
        retry_delays = []

        while attempts < max_attempts:
            try:
                processor(data)
                return True
            except Exception:
                attempts += 1
                if attempts < max_attempts:
                    delay = 2 ** (attempts - 1)  # 1s, 2s, 4s
                    retry_delays.append(delay)
                    self._retry_counts[job_id] = attempts

        self._delays.append({'job_id': job_id, 'delays': retry_delays})
        return False