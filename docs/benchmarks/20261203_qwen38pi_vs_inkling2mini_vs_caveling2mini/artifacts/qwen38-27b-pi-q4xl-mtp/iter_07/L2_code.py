import time
from typing import Any, Callable, Dict


class JobQueue:
    def __init__(self):
        self._jobs: Dict[str, Any] = {}
        self._retry_counts: Dict[str, int] = {}
        self._recorded_delays: Dict[str, list] = {}

    def add_job(self, job_id: str, data: Any) -> None:
        self._jobs[job_id] = data
        if job_id not in self._retry_counts:
            self._retry_counts[job_id] = 0
        if job_id not in self._recorded_delays:
            self._recorded_delays[job_id] = []

    def process_job(self, job_id: str, processor: Callable) -> bool:
        data = self._jobs.get(job_id)
        max_attempts = 4
        delays = [1, 2, 4]

        for attempt in range(max_attempts):
            try:
                processor(data)
                return True
            except Exception:
                if attempt < max_attempts - 1:
                    # Record the delay for exponential backoff
                    self._recorded_delays[job_id].append(delays[attempt])
                    self._retry_counts[job_id] = attempt + 1
                else:
                    # All attempts exhausted
                    self._retry_counts[job_id] = max_attempts - 1
                    return False

        return False

    def get_retry_count(self, job_id: str) -> int:
        return self._retry_counts.get(job_id, 0)

    def get_recorded_delays(self, job_id: str) -> list:
        return self._recorded_delays.get(job_id, [])