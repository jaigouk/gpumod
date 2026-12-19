from __future__ import annotations

import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Dict, Optional


class JobQueue:
    """A simple FIFO job queue with background processing."""

    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"

    @dataclass
    class Job:
        job_id: str
        data: Dict[str, object]
        status: str = "pending"
        result: Optional[Dict[str, object]] = None
        error: Optional[str] = None
        enqueued_at: float = field(default_factory=time.time)
        started_at: Optional[float] = None
        finished_at: Optional[float] = None

    def __init__(
        self,
        handler: Optional[Callable[[Dict[str, object]], Dict[str, object]]] = None,
        auto_start: bool = False,
    ) -> None:
        self._pending: deque["JobQueue.Job"] = deque()
        self._jobs: Dict[str, "JobQueue.Job"] = {}
        self._lock = threading.RLock()
        self._work_ready = threading.Condition(self._lock)
        self._handler = handler or self._default_handler
        self._worker: Optional[threading.Thread] = None
        self._running = False

        if auto_start:
            self.start()

    # ------------------------------------------------------------------ API

    def add_job(self, job_id: str, data: Dict[str, object]) -> str:
        """Enqueue a job and return its job_id."""
        with self._work_ready:
            if job_id in self._jobs:
                raise ValueError(f"Job already exists: {job_id!r}")

            job = self.Job(job_id=job_id, data=dict(data))
            self._jobs[job_id] = job
            self._pending.append(job)
            self._work_ready.notify()
            return job_id

    def get_result(self, job_id: str) -> Optional[Dict[str, object]]:
        """Return the result of a completed job, or None if not available."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job.status != self.COMPLETED:
                return None
            return dict(job.result or {})

    def get_status(self, job_id: str) -> Optional[str]:
        with self._lock:
            job = self._jobs.get(job_id)
            return job.status if job else None

    def pending_count(self) -> int:
        with self._lock:
            return len(self._pending)

    def process_next(self, block: bool = False, timeout: Optional[float] = None) -> bool:
        """Process a single job (FIFO). Returns True if a job was processed."""
        with self._work_ready:
            if not self._pending:
                if not block:
                    return False
                self._work_ready.wait(timeout)
                if not self._pending:
                    return False
            job = self._pending.popleft()

        job.status = self.PROCESSING
        job.started_at = time.time()

        try:
            result = self._handler(dict(job.data))
            job.result = dict(result) if isinstance(result, dict) else {"result": result}
            job.status = self.COMPLETED
        except Exception as exc:  # noqa: BLE001
            job.status = self.FAILED
            job.error = f"{type(exc).__name__}: {exc}"

        job.finished_at = time.time()
        return True

    def drain(self) -> int:
        """Process every job currently in the queue; return jobs processed."""
        processed = 0
        while self.pending_count():
            if not self.process_next():
                break
            processed += 1
        return processed

    def start(self) -> None:
        """Start a background worker thread that consumes the queue."""
        with self._lock:
            if self._running:
                return
            self._running = True
            self._worker = threading.Thread(
                target=self._run, name=f"JobQueueWorker-{id(self):x}", daemon=True
            )
            self._worker.start()

    def stop(self, timeout: Optional[float] = 5.0) -> None:
        """Stop the background worker thread."""
        with self._lock:
            if not self._running:
                return
            self._running = False
            self._work_ready.notify_all()
        worker, self._worker = self._worker, None
        if worker and timeout is not None:
            worker.join(timeout)

    def __len__(self) -> int:
        return len(self._jobs)

    def __enter__(self) -> "JobQueue":
        self.start()
        return self

    def __exit__(self, *exc_info) -> None:
        self.stop()

    # ------------------------------------------------------------- internals

    def _run(self) -> None:
        while True:
            with self._lock:
                if not self._running and not self._pending:
                    return
            self.process_next(block=True)

    @staticmethod
    def _default_handler(data: Dict[str, object]) -> Dict[str, object]:
        return {"status": "ok", "echo": dict(data)}


if __name__ == "__main__":
    queue = JobQueue()
    job_id = queue.add_job("job1", {"task": "process_data"})
    queue.process_next()
    print(get_result := queue.get_result(job_id), get_status := queue.get_status(job_id))