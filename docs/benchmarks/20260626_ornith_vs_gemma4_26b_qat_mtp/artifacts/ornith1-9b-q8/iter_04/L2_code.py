from __future__ import annotations
from typing import Callable, Dict, List, Optional


class JobQueue:
    def __init__(self):
        self._jobs: Dict[str, Dict[str, object]] = {}

    def add_job(self, job_id: str, data: dict) -> bool:
        self._jobs[job_id] = {"data": data, "retry_count": 0, "delays": []}
        return True

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self._jobs:
            raise KeyError(f"Job '{job_id}' not found")

        job = self._jobs[job_id]
        max_attempts = 4
        delays = [1, 2, 4]

        for attempt in range(max_attempts):
            try:
                processor(job["data"])
                job["retry_count"] = attempt
                return True
            except Exception:
                if attempt < len(delays):
                    job["delays"].append(delays[attempt])
                    job["retry_count"] = attempt + 1

        return False