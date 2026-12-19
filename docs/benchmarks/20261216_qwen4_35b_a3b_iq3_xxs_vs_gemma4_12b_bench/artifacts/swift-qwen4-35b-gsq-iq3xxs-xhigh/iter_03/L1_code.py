from collections import deque
from typing import Callable, Dict, List, Optional


class JobQueue:
    """Simple FIFO job queue: jobs are stored until processed, results keyed by job_id."""

    def __init__(self, handler: Optional[Callable[[dict], dict]] = None) -> None:
        self._pending: Dict[str, dict] = {}
        self._results: Dict[str, dict] = {}
        self._queue: deque = deque()
        self._handler = handler

    @staticmethod
    def _default_handler(data: dict) -> dict:
        return {"status": "completed", "data": data}

    def add_job(self, job_id: str, data: dict) -> str:
        if not isinstance(job_id, str) or not job_id:
            raise ValueError("job_id must be a non-empty string")
        if not isinstance(data, dict):
            raise TypeError("data must be a dict")
        if job_id in self._pending or job_id in self._results:
            raise ValueError(f"job_id '{job_id}' already exists")
        self._pending[job_id] = data
        self._queue.append(job_id)
        return job_id

    def get_result(self, job_id: str) -> Optional[dict]:
        return self._results.get(job_id)

    def process_next(self) -> Optional[str]:
        if not self._queue:
            return None
        job_id = self._queue.popleft()
        data = self._pending.pop(job_id)
        handler = self._handler if self._handler is not None else self._default_handler
        self._results[job_id] = handler(data)
        return job_id

    def process_all(self) -> List[str]:
        processed = []
        while self._queue:
            processed.append(self.process_next())
        return processed

    def pending_count(self) -> int:
        return len(self._queue)