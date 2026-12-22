from typing import Callable

class JobQueue:
    def __init__(self):
        self._jobs = {}
        self._retry_counts = {}
        self._delay_records = {}

    def add_job(self, job_id: str, data):
        self._jobs[job_id] = data

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self._jobs:
            return False

        data = self._jobs[job_id]
        attempts = 4
        base_delay = 1

        for attempt in range(attempts):
            try:
                processor(data)
                return True
            except Exception:
                if attempt == attempts - 1:
                    return False

                delay = base_delay * (2 ** attempt)

                if job_id not in self._retry_counts:
                    self._retry_counts[job_id] = 0

                self._retry_counts[job_id] += 1

                if job_id not in self._delay_records:
                    self._delay_records[job_id] = []

                self._delay_records[job_id].append({
                    "attempt": attempt + 1,
                    "delay": delay
                })

        return False