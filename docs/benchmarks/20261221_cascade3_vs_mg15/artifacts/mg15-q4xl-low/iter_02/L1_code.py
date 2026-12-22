from collections import deque
from typing import Dict, Optional


class JobQueue:
    def __init__(self):
        self._queue: deque[tuple[str, dict]] = deque()
        self._results: Dict[str, dict] = {}
        self._jobs: Dict[str, dict] = {}

    def add_job(self, job_id: str, data: dict) -> str:
        self._queue.append((job_id, data))
        self._jobs[job_id] = data
        self._process_queue()
        return job_id

    def _process_queue(self) -> None:
        while self._queue:
            job_id, data = self._queue.popleft()
            self._results[job_id] = {
                "job_id": job_id,
                "data": data,
                "status": "completed",
            }

    def get_result(self, job_id: str) -> Optional[dict]:
        return self._results.get(job_id)