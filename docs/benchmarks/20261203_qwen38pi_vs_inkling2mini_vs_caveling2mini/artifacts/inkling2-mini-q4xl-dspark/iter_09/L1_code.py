from collections import deque
from typing import Callable, Optional


class JobQueue:
    def __init__(self, processor: Optional[Callable[[dict], dict]] = None):
        self._pending = deque()
        self._pending_ids = set()
        self._results = {}
        self._processor = processor

    def add_job(self, job_id: str, data: dict) -> str:
        if job_id in self._pending_ids or job_id in self._results:
            raise ValueError(f"job_id '{job_id}' already exists")
        self._pending.append({"job_id": job_id, "data": data})
        self._pending_ids.add(job_id)
        return job_id

    def process_next(self) -> Optional[str]:
        if not self._pending:
            return None
        job = self._pending.popleft()
        self._pending_ids.discard(job["job_id"])
        if self._processor is not None:
            result = self._processor(job["data"])
        else:
            result = {
                "job_id": job["job_id"],
                "status": "completed",
                "data": job["data"],
            }
        self._results[job["job_id"]] = result
        return job["job_id"]

    def process_all(self) -> None:
        while self._pending:
            self.process_next()

    def get_result(self, job_id: str):
        return self._results.get(job_id)