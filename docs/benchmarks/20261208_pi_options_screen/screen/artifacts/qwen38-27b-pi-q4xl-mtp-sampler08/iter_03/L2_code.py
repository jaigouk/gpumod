from typing import Callable, Any, Dict


class JobQueue:
    def __init__(self):
        self._jobs: Dict[str, Any] = {}
        self._retry_counts: Dict[str, int] = {}
        self._backoff_delays: Dict[str, list] = {}

    def add_job(self, job_id: str, data: Any) -> None:
        if job_id in self._jobs:
            raise ValueError(f"Job with id {job_id} already exists")
        self._jobs[job_id] = data
        self._retry_counts[job_id] = 0
        self._backoff_delays[job_id] = []

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self._jobs:
            raise KeyError(f"Job with id {job_id} does not exist")

        data = self._jobs[job_id]
        attempt = 0
        max_attempts = 4

        while attempt < max_attempts:
            try:
                processor(data)
                return True
            except Exception:
                attempt += 1
                if attempt < max_attempts:
                    delay = 2 ** (attempt - 1)
                    self._backoff_delays[job_id].append(delay)
                    self._retry_counts[job_id] = attempt

        return False