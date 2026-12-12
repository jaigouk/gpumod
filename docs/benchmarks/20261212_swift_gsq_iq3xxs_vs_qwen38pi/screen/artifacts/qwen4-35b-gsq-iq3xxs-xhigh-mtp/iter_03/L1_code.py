from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Deque, Dict, Iterator, Optional


@dataclass
class Job:
    job_id: str
    data: Dict[str, Any]
    status: str = "pending"          # pending | running | completed | failed
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    created_at: float = field(default_factory=time.time)


Handler = Callable[[Dict[str, Any]], Dict[str, Any]]


def _default_handler(data: Dict[str, Any]) -> Dict[str, Any]:
    return {"status": "ok", "echo": data}


class JobQueue:
    """Simple in-memory FIFO job queue."""

    def __init__(self, handler: Optional[Handler] = None, auto_start: bool = False) -> None:
        self._queue: Deque[Job] = deque()
        self._jobs: Dict[str, Job] = {}
        self._order: list[str] = []
        self._lock = threading.RLock()
        self._done = threading.Event()
        self._stop = threading.Event()
        self._worker: Optional[threading.Thread] = None
        self._handler: Handler = handler or _default_handler

        if auto_start:
            self.start()

    # ---------------- public API ----------------

    def add_job(self, job_id: str, data: dict) -> str:
        with self._lock:
            if job_id in self._jobs:
                raise ValueError(f"duplicate job_id: {job_id!r}")
            job = Job(job_id=job_id, data=dict(data))
            self._jobs[job_id] = job
            self._order.append(job_id)
            self._queue.append(job)
            self._done.clear()
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job.status != "completed":
                return None
            return dict(job.result or {})

    def get_status(self, job_id: str) -> str | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return job.status if job else None

    def get_job(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    def pending_count(self) -> int:
        with self._lock:
            return len(self._queue)

    def is_empty(self) -> bool:
        return self.pending_count() == 0

    # ---------------- processing ----------------

    def process_next(self) -> dict | None:
        """Pop the oldest pending job, run it, store the result."""
        job = self._next_job()
        if job is None:
            return None
        return self._execute(job)

    def process_all(self) -> Dict[str, dict | None]:
        """Drain the queue in FIFO order. Returns {job_id: result | None}."""
        results: Dict[str, dict | None] = {}
        while True:
            job = self._next_job()
            if job is None:
                return results
            results[job.job_id] = self._execute(job)

    def results(self) -> Dict[str, dict | None]:
        with self._lock:
            ids = list(self._order)
        return {jid: self.get_result(jid) for jid in ids}

    def wait(self, timeout: Optional[float] = None) -> bool:
        """Block until the queue is empty (for use with start())."""
        return self._done.wait(timeout)

    # ---------------- background worker (optional) ----------------

    def start(self) -> None:
        if self._worker and self._worker.is_alive():
            return
        self._stop.clear()
        self._worker = threading.Thread(target=self._run_loop, daemon=True)
        self._worker.start()

    def stop(self, timeout: float = 1.0) -> None:
        self._stop.set()
        if self._worker:
            self._worker.join(timeout)
            self._worker = None

    def __enter__(self) -> "JobQueue":
        self.start()
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.wait()
        self.stop()

    def _run_loop(self) -> None:
        while not self._stop.is_set():
            if self.process_next() is None and self._stop.wait(0.01):
                break
            if self.is_empty():
                self._done.set()
                if self._stop.is_set():
                    break

    # ---------------- internals ----------------

    def _next_job(self) -> Job | None:
        with self._lock:
            return self._queue.popleft() if self._queue else None

    def _execute(self, job: Job) -> dict | None:
        job.status = "running"
        try:
            result = self._handler(job.data)
        except Exception as exc:            # noqa: BLE001
            job.status = "failed"
            job.error = f"{type(exc).__name__}: {exc}"
            return None
        job.status = "completed"
        job.result = dict(result) if isinstance(result, dict) else {"value": result}
        return job.result

    def __len__(self) -> int:
        with self._lock:
            return len(self._jobs)

    def __iter__(self) -> Iterator[str]:
        with self._lock:
            return iter(list(self._order))


if __name__ == "__main__":
    def handler(data: dict) -> dict:
        return {"processed": data["task"], "items": data.get("items", 0)}

    queue = JobQueue(handler)

    for i, task in enumerate(["process_data", "send_email", "resize_image"]):
        queue.add_job(f"job{i}", {"task": task, "items": i})

    while queue.process_next() is not None:
        pass

    for job_id in queue:
        print(job_id, queue.get_status(job_id), queue.get_result(job_id))