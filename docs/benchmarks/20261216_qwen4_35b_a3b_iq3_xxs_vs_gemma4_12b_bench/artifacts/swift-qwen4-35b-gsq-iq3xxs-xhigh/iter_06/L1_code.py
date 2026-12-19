"""A minimal FIFO job queue."""

from collections import deque
from typing import Callable, Deque, Dict, Optional


class JobQueue:
    """Store jobs, process them in FIFO order, retrieve results by job_id."""

    def __init__(self, handler: Optional[Callable[[dict], dict]] = None) -> None:
        self._pending: Deque[str] = deque()
        self._jobs: Dict[str, dict] = {}
        self._results: Dict[str, dict] = {}
        self._failed: Dict[str, str] = {}
        self._handler = handler if handler is not None else self._default_handler

    @staticmethod
    def _default_handler(data: dict) -> dict:
        return {"status": "completed", "echo": data}

    def add_job(self, job_id: str, data: dict) -> str:
        """Queue a job and return its id."""
        if not isinstance(job_id, str) or not job_id:
            raise ValueError("job_id must be a non-empty string")
        if job_id in self._jobs:
            raise ValueError(f"job_id already exists: {job_id!r}")
        self._jobs[job_id] = dict(data)
        self._pending.append(job_id)
        return job_id

    def get_result(self, job_id: str) -> Optional[dict]:
        """Return the result of a completed job, else None."""
        return self._results.get(job_id)

    def process_next(self) -> Optional[dict]:
        """Process the oldest pending job; return its result, or None if empty."""
        if not self._pending:
            return None
        job_id = self._pending.popleft()
        try:
            result = self._handler(self._jobs[job_id])
        except Exception as exc:  # noqa: BLE001
            self._failed[job_id] = f"{type(exc).__name__}: {exc}"
            return None
        self._results[job_id] = result
        return result

    def process_all(self) -> int:
        """Drain the queue; return the number of jobs processed."""
        count = 0
        while self._pending:
            self.process_next()
            count += 1
        return count

    @property
    def pending(self) -> int:
        return len(self._pending)

    def is_complete(self, job_id: str) -> bool:
        return job_id in self._results

    def error(self, job_id: str) -> Optional[str]:
        return self._failed.get(job_id)