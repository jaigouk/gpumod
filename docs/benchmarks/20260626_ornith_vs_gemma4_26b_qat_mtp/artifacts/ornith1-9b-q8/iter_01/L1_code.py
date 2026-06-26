from collections import deque
from typing import Dict, Optional


class JobQueue:
    def __init__(self):
        self._pending: deque = deque()
        self._results: Dict[str, dict] = {}

    def add_job(self, job_id: str, data: dict) -> str:
        self._pending.append((job_id, data))
        return job_id

    def get_result(self, job_id: str) -> Optional[dict]:
        return self._results.get(job_id)

    def process_next(self) -> Optional[tuple[str, dict]]:
        if self._pending:
            job_id, data = self._pending.popleft()
            result = {"status": "completed", "job_id": job_id, "data": data}
            self._results[job_id] = result
            return job_id, result
        return None