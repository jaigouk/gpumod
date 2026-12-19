from collections import deque
from typing import Any, Callable, Deque, Dict, Optional, Tuple


class JobQueue:
    """FIFO job queue that stores jobs until processed."""

    def __init__(
        self,
        handler: Optional[Callable[[dict], dict]] = None,
        auto_process: bool = False,
    ) -> None:
        self._pending: Deque[Tuple[str, dict]] = deque()
        self._results: Dict[str, dict] = {}
        self._statuses: Dict[str, str] = {}
        self._handler: Callable[[dict], dict] = handler or (
            lambda data: {"status": "completed", "data": data}
        )
        self._auto_process = auto_process

    # ---------------------------------------------------------------- API

    def add_job(self, job_id: str, data: dict) -> str:
        if self.contains(job_id):
            raise ValueError(f"duplicate job_id: {job_id!r}")
        self._pending.append((job_id, dict(data)))
        self._statuses[job_id] = "queued"
        if self._auto_process:
            self.process_next()
        return job_id

    def get_result(self, job_id: str) -> Optional[dict]:
        return self._results.get(job_id)

    def status(self, job_id: str) -> Optional[str]:
        return self._statuses.get(job_id)

    def contains(self, job_id: str) -> bool:
        return job_id in self._results or any(j == job_id for j, _ in self._pending)

    # ---------------------------------------------------------------- processing

    def process_next(self) -> Optional[str]:
        if not self._pending:
            return None
        job_id, data = self._pending.popleft()
        try:
            result = self._handler(data)
        except Exception as exc:  # noqa: BLE001
            result = {"status": "failed", "error": str(exc)}
        self._results[job_id] = result
        self._statuses[job_id] = result.get("status", "completed")
        return job_id

    def process_all(self) -> list:
        processed = []
        while self._pending:
            processed.append(self.process_next())
        return processed

    # ---------------------------------------------------------------- introspection

    def __len__(self) -> int:
        return len(self._pending) + len(self._results)

    def __iter__(self):
        yield from (job_id for job_id, _ in self._pending)
        yield from self._results

    def __repr__(self) -> str:
        return f"JobQueue(queued={len(self._pending)}, done={len(self._results)})"