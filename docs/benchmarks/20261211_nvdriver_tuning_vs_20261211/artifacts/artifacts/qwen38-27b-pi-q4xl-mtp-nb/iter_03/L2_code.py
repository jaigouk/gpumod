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
            raise ValueError(f"Job with id '{job_id}' not found")

        data = self._jobs[job_id]
        max_attempts = 4
        attempts = 0
        last_exception = None

        while attempts < max_attempts:
            try:
                processor(data)
                return True
            except Exception as e:
                last_exception = e
                attempts += 1
                self._retry_counts[job_id] = attempts - 1

                if attempts < max_attempts:
                    # Record exponential backoff delay: 1s, 2s, 4s
                    delay = 2 ** (attempts - 1)
                    self._recorded_delays[job_id].append(delay)

        return False