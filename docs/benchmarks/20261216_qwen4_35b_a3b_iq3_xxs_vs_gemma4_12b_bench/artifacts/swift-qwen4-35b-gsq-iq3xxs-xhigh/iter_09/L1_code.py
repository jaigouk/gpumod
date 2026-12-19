import threading
import uuid
from collections import deque
from typing import Callable, Dict, Iterable, List, Optional


class JobQueue:
    """Minimal FIFO job queue.

    Jobs are stored internally in insertion order until processed.
    """

    def __init__(self, handler: Optional[Callable[[dict], dict]] = None,
                 auto_process: bool = False):
        self._pending: deque = deque()          # job_ids in FIFO order
        self._jobs: Dict[str, dict] = {}        # job_id -> input data
        self._results: Dict[str, dict] = {}     # job_id -> result data
        self._status: Dict[str, str] = {}       # job_id -> pending|done|failed
        self._handler = handler
        self._auto_process = auto_process
        self._lock = threading.RLock()

    # ------------------------------------------------------------------ API

    def add_job(self, job_id: Optional[str], data: dict) -> str:
        with self._lock:
            job_id = job_id or uuid.uuid4().hex
            if job_id in self._jobs:
                raise ValueError(f"duplicate job_id: {job_id}")
            self._jobs[job_id] = dict(data)
            self._status[job_id] = "pending"
            self._pending.append(job_id)

        if self._auto_process:
            self.process_next()
        return job_id

    def get_result(self, job_id: str) -> Optional[dict]:
        with self._lock:
            if job_id not in self._jobs:
                raise KeyError(f"unknown job_id: {job_id}")
            return self._results.get(job_id)

    def status(self, job_id: str) -> str:
        with self._lock:
            return self._status[job_id]

    # ---------------------------------------------------------- Processing

    def process_next(self) -> Optional[dict]:
        """Process the oldest pending job; returns its result or None."""
        with self._lock:
            if not self._pending:
                return None
            job_id = self._pending.popleft()
            data = self._jobs[job_id]

        result = self._run(data)
        with self._lock:
            self._results[job_id] = result
        return result

    def process_all(self) -> None:
        while self.process_next() is not None:
            pass

    def drain(self) -> List[str]:
        """Remove all pending job_ids without processing."""
        with self._lock:
            ids = list(self._pending)
            self._pending.clear()
            for jid in ids:
                self._status[jid] = "dropped"
            return ids

    def pending_ids(self) -> List[str]:
        with self._lock:
            return list(self._pending)

    def __len__(self) -> int:
        with self._lock:
            return len(self._jobs)

    # ------------------------------------------------------------- Internals

    def _run(self, data: dict) -> dict:
        if self._handler is None:
            return {"status": "ok", "data": data}
        try:
            out = self._handler(data)
            return out if isinstance(out, dict) else {"result": out}
        except Exception as exc:  # noqa: BLE001
            with self._lock:
                pass
            raise


def _mark_failed(queue: "JobQueue", job_id: str, exc: Exception) -> None:
    with queue._lock:
        queue._status[job_id] = "failed"
        queue._results[job_id] = {"error": str(exc)}