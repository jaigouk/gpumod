from __future__ import annotations

import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional


@dataclass
class Job:
    job_id: str
    data: dict
    handler: Optional[Callable[[dict], Any]] = None
    status: str = "pending"  # pending | running | done | failed
    result: Optional[dict] = None
    error: Optional[str] = None
    created_at: float = field(default_factory=time.time)
    finished_at: Optional[float] = None


class JobQueue:
    """
    A minimal FIFO job queue.

    Jobs are stored internally in the order they are added and are executed
    by one or more background worker threads. Results are retrievable by
    job_id once a job finishes.
    """

    def __init__(
        self,
        handler: Optional[Callable[[dict], Any]] = None,
        num_workers: int = 1,
        auto_start: bool = True,
    ) -> None:
        self._jobs: Dict[str, Job] = {}
        self._order: deque[str] = deque()
        self._lock = threading.Lock()
        self._ready = threading.Condition(self._lock)
        self._handler = handler or self._default_handler
        self._num_workers = max(1, num_workers)
        self._workers: List[threading.Thread] = []
        self._running = False

        if auto_start:
            self.start()

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def add_job(
        self, job_id: str, data: dict, handler: Optional[Callable[[dict], Any]] = None
    ) -> str:
        """Enqueue a job and return its job_id."""
        if not isinstance(job_id, str) or not job_id:
            raise ValueError("job_id must be a non-empty string")
        with self._lock:
            if job_id in self._jobs:
                raise ValueError(f"duplicate job_id: {job_id!r}")
            job = Job(job_id=job_id, data=dict(data), handler=handler)
            self._jobs[job_id] = job
            self._order.append(job_id)
            self._ready.notify_all()
        return job_id

    def submit(self, data: dict, handler: Optional[Callable[[dict], Any]] = None) -> str:
        """Convenience: enqueue with an auto-generated job_id."""
        return self.add_job(f"job-{uuid.uuid4().hex[:12]}", data, handler)

    def get_result(self, job_id: str, timeout: Optional[float] = None) -> Optional[dict]:
        """
        Return the result dict of a finished job.

        Returns None if the job is unknown, still pending/running, or failed.
        If `timeout` is given, wait up to that many seconds for completion.
        """
        deadline = None if timeout is None else time.monotonic() + timeout

        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            while job.status in ("pending", "running"):
                if deadline is None:
                    self._ready.wait()
                else:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        return None
                    self._ready.wait(remaining)
                job = self._jobs.get(job_id)
                if job is None:
                    return None
            return dict(job.result) if job.status == "done" and job.result else None

    def get_status(self, job_id: str) -> Optional[str]:
        with self._lock:
            job = self._jobs.get(job_id)
            return job.status if job else None

    def get_error(self, job_id: str) -> Optional[str]:
        with self._lock:
            job = self._jobs.get(job_id)
            return job.error if job else None

    def wait_for(self, job_ids: List[str], timeout: Optional[float] = None) -> bool:
        """Block until all given jobs are finished (done or failed)."""
        deadline = None if timeout is None else time.monotonic() + timeout
        pending = set(job_ids)
        with self._lock:
            while pending:
                unresolved = set()
                for jid in pending:
                    job = self._jobs.get(jid)
                    if job is None or job.status in ("pending", "running"):
                        unresolved.add(jid)
                if not unresolved:
                    return True
                if deadline is None:
                    self._ready.wait()
                else:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        return False
                    self._ready.wait(remaining)
        return False

    def size(self) -> int:
        """Number of jobs stored (pending + running + finished, not yet purged)."""
        with self._lock:
            return len(self._jobs)

    def pending(self) -> int:
        with self._lock:
            return len(self._order)

    def next_job_id(self) -> Optional[str]:
        with self._lock:
            return self._order[0] if self._order else None

    def purge(self) -> int:
        """Drop all finished jobs; returns how many were removed."""
        with self._lock:
            finished = [
                jid for jid, job in self._jobs.items() if job.status in ("done", "failed")
            ]
            for jid in finished:
                del self._jobs[jid]
            return len(finished)

    # ------------------------------------------------------------------ #
    # Worker lifecycle
    # ------------------------------------------------------------------ #
    def start(self) -> None:
        with self._lock:
            if self._running:
                return
            self._running = True
            for i in range(self._num_workers):
                t = threading.Thread(
                    target=self._worker_loop,
                    name=f"job-queue-worker-{i}",
                    daemon=True,
                )
                t.start()
                self._workers.append(t)

    def stop(self, timeout: float = 1.0) -> None:
        with self._lock:
            if not self._running:
                return
            self._running = False
            self._ready.notify_all()
        deadline = time.monotonic() + timeout
        for t in self._workers:
            remaining = deadline - time.monotonic()
            if t.is_alive():
                t.join(max(0.0, remaining))
        self._workers.clear()

    def run_pending(self) -> None:
        """Process everything currently queued, synchronously (no workers)."""
        while True:
            job_id = self._dequeue()
            if job_id is None:
                return
            self._execute(job_id)

    def __enter__(self) -> "JobQueue":
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #
    def _dequeue(self) -> Optional[str]:
        with self._lock:
            if not self._order:
                return None
            job_id = self._order.popleft()
            job = self._jobs.get(job_id)
            if job is None:
                return None
            job.status = "running"
            return job_id

    def _execute(self, job_id: str) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return
            handler = job.handler or self._handler
            data = dict(job.data)
        try:
            outcome = handler(data)
            result = {"status": "ok", "result": outcome} if not isinstance(outcome, dict) else dict(outcome)
            with self._lock:
                job.status = "done"
                job.result = result
                job.error = None
                job.finished_at = time.time()
                self._ready.notify_all()
        except Exception as exc:  # noqa: BLE001
            with self._lock:
                job.status = "failed"
                job.result = None
                job.error = f"{type(exc).__name__}: {exc}"
                job.finished_at = time.time()
                self._ready.notify_all()

    def _worker_loop(self) -> None:
        while True:
            with self._lock:
                if not self._running:
                    return
                while not self._order and self._running:
                    self._ready.wait()
                if not self._running and not self._order:
                    return
                job_id = self._dequeue_nolock()
            if job_id:
                self._execute(job_id)

    def _dequeue_nolock(self) -> Optional[str]:
        # Called while holding self._lock
        if not self._order:
            return None
        job_id = self._order.popleft()
        job = self._jobs.get(job_id)
        if job is None:
            return None
        job.status = "running"
        return job_id

    @staticmethod
    def _default_handler(data: dict) -> dict:
        return {"status": "ok", "echo": data}