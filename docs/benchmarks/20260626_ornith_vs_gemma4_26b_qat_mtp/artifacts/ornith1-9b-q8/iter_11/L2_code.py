from typing import Callable, Dict, Any
import time


class JobQueue:
    def __init__(self):
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._retry_counts: Dict[str, int] = {}

    def add_job(self, job_id: str, data: Dict[str, Any]) -> None:
        self._jobs[job_id] = dict(data)
        self._retry_counts[job_id] = 0

    def process_job(self, job_id: str, processor: Callable) -> bool:
        delays = [1, 2, 4]
        for attempt in range(4):
            try:
                processor(self._jobs[job_id])
                return True
            except Exception:
                self._retry_counts[job_id] += 1
                if attempt < len(delays):
                    self._jobs[job_id]["retry_delay"] = delays[attempt]
        return False