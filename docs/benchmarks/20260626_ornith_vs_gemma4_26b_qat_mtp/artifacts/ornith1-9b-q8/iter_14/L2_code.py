from typing import Callable, Dict, Any
import time

class JobQueue:
    def __init__(self):
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._retry_counts: Dict[str, int] = {}

    def add_job(self, job_id: str, data: Dict[str, Any]) -> None:
        self._jobs[job_id] = data
        self._retry_counts[job_id] = 0

    def process_job(self, job_id: str, processor: Callable) -> bool:
        delays = [1, 2, 4]
        for attempt in range(4):
            if attempt > 0:
                self._retry_counts[job_id] = attempt
                self._jobs[job_id]["retry_delays"] = self._jobs[job_id].get("retry_delays", []) + [delays[attempt - 1]]
            try:
                result = processor(self._jobs[job_id])
                return True
            except Exception:
                continue
        return False