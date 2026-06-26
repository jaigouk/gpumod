from collections import deque
from typing import Dict, Optional


class JobQueue:
    def __init__(self):
        self._jobs: deque = deque()
        self._results: Dict[str, dict] = {}

    def add_job(self, job_id: str, data: dict) -> str:
        self._jobs.append((job_id, data))
        return job_id

    def get_result(self, job_id: str) -> Optional[dict]:
        return self._results.get(job_id)

    def process_jobs(self, process_fn):
        while self._jobs:
            job_id, data = self._jobs.popleft()
            try:
                result = process_fn(data)
                self._results[job_id] = result
            except Exception as e:
                self._results[job_id] = {"error": str(e)}

    def is_empty(self) -> bool:
        return len(self._jobs) == 0

    def size(self) -> int:
        return len(self._jobs)