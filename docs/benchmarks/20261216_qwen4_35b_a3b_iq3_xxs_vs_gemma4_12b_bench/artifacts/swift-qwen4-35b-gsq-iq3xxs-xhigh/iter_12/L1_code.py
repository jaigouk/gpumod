from collections import deque
from typing import Any, Callable, Dict, Optional
import uuid


class JobQueue:
    """Minimal FIFO job queue."""

    def __init__(self, handler: Optional[Callable[[dict], dict]] = None) -> None:
        self._pending: deque[tuple[str, dict]] = deque()
        self._results: Dict[str, dict] = {}
        self._handler: Optional[Callable[[dict], dict]] = handler

    # ---- queue interface -------------------------------------------------
    def add_job(self, job_id: str, data: dict) -> str:
        if job_id in self._results or any(jid == job_id for jid, _ in self._pending):
            raise ValueError(f"duplicate job_id: {job_id}")
        self._pending.append((job_id, dict(data)))
        return job_id

    def get_result(self, job_id: str) -> Optional[dict]:
        return self._results.get(job_id)

    # ---- processing ------------------------------------------------------
    def process_next(self) -> Optional[str]:
        """Process the oldest pending job; returns its job_id or None if empty."""
        if not self._pending:
            return None
        job_id, data = self._pending.popleft()
        self._results[job_id] = self._execute(data)
        return job_id

    def process_all(self) -> int:
        count = 0
        while self._pending:
            self.process_next()
            count += 1
        return count

    def _execute(self, data: dict) -> dict:
        if self._handler is not None:
            return self._handler(data)
        return {"job_id": str(uuid.uuid4()), "status": "completed", "data": data}

    # ---- helpers ---------------------------------------------------------
    def pending(self) -> int:
        return len(self._pending)

    def __len__(self) -> int:
        return len(self._pending)