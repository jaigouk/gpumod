import time
from typing import Any, Callable, Dict, List, Optional


class JobQueue:
    def __init__(self):
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._retry_counts: Dict[str, int] = {}
        self._backoff_delays: Dict[str, List[float]] = {}

    def add_job(self, job_id: str, data: Dict[str, Any]) -> None:
        self._jobs[job_id] = data
        self._retry_counts[job_id] = 0
        self._backoff_delays[job_id] = []

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self._jobs:
            raise ValueError(f"Job {job_id} not found in queue")

        data = self._jobs[job_id]
        max_attempts = 4
        base_delay = 1.0

        for attempt in range(max_attempts):
            try:
                processor(data)
                return True
            except Exception:
                if attempt < max_attempts - 1:
                    delay = base_delay * (2 ** attempt)
                    self._backoff_delays[job_id].append(delay)
                    self._retry_counts[job_id] = attempt + 1
                else:
                    self._retry_counts[job_id] = max_attempts - 1

        return False