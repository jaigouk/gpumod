from collections import deque
from dataclasses import dataclass
from typing import Callable, Deque, Dict, Optional


def default_handler(data: dict) -> dict:
    """Default job handler: echo the payload back as the result."""
    return {"status": "completed", "data": data}


@dataclass
class Job:
    job_id: str
    data: dict
    result: Optional[dict] = None
    done: bool = False


class JobQueue:
    def __init__(self, handler: Optional[Callable[[dict], dict]] = None) -> None:
        self._pending: Deque[str] = deque()
        self._jobs: Dict[str, Job] = {}
        self._handler: Callable[[dict], dict] = handler or default_handler

    def add_job(self, job_id: str, data: dict) -> str:
        if not isinstance(job_id, str) or not job_id:
            raise ValueError("job_id must be a non-empty string")
        if job_id in self._jobs:
            raise ValueError(f"duplicate job_id: {job_id!r}")
        self._jobs[job_id] = Job(job_id=job_id, data=data)
        self._pending.append(job_id)
        return job_id

    def get_result(self, job_id: str) -> Optional[dict]:
        job = self._jobs.get(job_id)
        if job is None or not job.done:
            return None
        return job.result

    def process_next(self) -> Optional[str]:
        """Process the oldest pending job (FIFO). Returns its job_id."""
        if not self._pending:
            return None
        job_id = self._pending.popleft()
        job = self._jobs[job_id]
        job.result = self._handler(job.data)
        job.done = True
        return job_id

    def process_all(self) -> int:
        """Process every pending job. Returns how many were processed."""
        count = 0
        while self._pending:
            self.process_next()
            count += 1
        return count

    def pending_count(self) -> int:
        return len(self._pending)

    def __len__(self) -> int:
        return len(self._jobs)