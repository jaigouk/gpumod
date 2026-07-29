import time
from typing import Callable, Dict, Any


class JobQueue:
    def __init__(self):
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._retry_delays = [1, 2, 4]  # seconds for exponential backoff

    def add_job(self, job_id: str, data: Dict[str, Any]):
        self._jobs[job_id] = {"data": data, "attempts": 0, "delays": []}

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self._jobs:
            return False

        job = self._jobs[job_id]
        data = job["data"]

        for attempt in range(4):  # initial + 3 retries
            try:
                processor(data)
                job["attempts"] = attempt + 1  # success on this attempt
                return True
            except Exception as e:
                if attempt < 3:  # not the last attempt
                    delay = self._retry_delays[attempt] if attempt < len(self._retry_delays) else self._retry_delays[-1]
                    job["delays"].append(delay)
                    # Simulate backoff without sleeping by recording intended delays
                job["attempts"] = attempt + 1
        return False