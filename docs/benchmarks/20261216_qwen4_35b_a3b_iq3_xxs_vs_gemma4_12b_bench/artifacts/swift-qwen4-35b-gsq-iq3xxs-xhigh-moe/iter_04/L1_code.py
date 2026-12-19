from collections import deque
from typing import Callable, Optional


class Job:
    __slots__ = ("job_id", "data", "result", "done")

    def __init__(self, job_id: str, data: dict) -> None:
        self.job_id = job_id
        self.data = data
        self.result: Optional[dict] = None
        self.done: bool = False


class JobQueue:
    def __init__(self, handler: Optional[Callable[[dict], dict]] = None) -> None:
        self._pending: deque[str] = deque()
        self._jobs: dict[str, Job] = {}
        self._handler: Callable[[dict], dict] = handler or self._default_handler

    @staticmethod
    def _default_handler(data: dict) -> dict:
        return {"status": "ok", "data": data}

    def add_job(self, job_id: str, data: dict) -> str:
        if job_id in self._jobs:
            raise ValueError(f"duplicate job_id: {job_id!r}")
        self._jobs[job_id] = Job(job_id, data)
        self._pending.append(job_id)
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        job = self._jobs.get(job_id)
        if job is None or not job.done:
            return None
        return job.result

    def process_next(self) -> Optional[str]:
        if not self._pending:
            return None
        job_id = self._pending.popleft()
        job = self._jobs[job_id]
        job.result = self._handler(job.data)
        job.done = True
        return job_id

    def process_all(self) -> None:
        while self._pending:
            self.process_next()

    def pending(self) -> int:
        return len(self._pending)

    def __len__(self) -> int:
        return len(self._jobs)