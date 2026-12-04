"""
A small thread-safe, FIFO job queue.

Jobs are stored internally in insertion order, processed by worker threads
in FIFO order, and their results are retrievable by job_id.
"""

from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional


class JobState(str, Enum):
    PENDING = "pending"
    STARTED = "started"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class Job:
    job_id: str
    data: Dict[str, Any]
    state: JobState = JobState.PENDING
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    created_at: float = field(default_factory=time.time)
    started_at: Optional[float] = None
    finished_at: Optional[float] = None

    def as_dict(self) -> Dict[str, Any]:
        return {
            "job_id": self.job_id,
            "data": dict(self.data),
            "state": self.state.value,
            "result": dict(self.result) if self.result is not None else None,
            "error": self.error,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
        }


def _default_handler(data: Dict[str, Any]) -> Dict[str, Any]:
    """Default no-op handler: echoes the payload back as the result."""
    return {"status": "completed", "data": dict(data)}


class JobQueue:
    """
    FIFO job queue.

    Usage:
        queue = JobQueue()
        job_id = queue.add_job("job1", {"task": "process_data"})
        result = queue.get_result("job1")
    """

    def __init__(
        self,
        num_workers: int = 1,
        handler: Optional[Callable[[Dict[str, Any]], Any]] = None,
        poll_timeout: float = 0.05,
        auto_start: bool = True,
    ) -> None:
        self._queue: "queue.Queue[str]" = queue.Queue()   # job_ids, FIFO
        self._jobs: Dict[str, Job] = {}                   # internal store
        self._lock = threading.RLock()
        self._done = threading.Condition(self._lock)     # notified on completion
        self._handler = handler or _default_handler
        self._poll_timeout = float(poll_timeout)
        self._stop_event = threading.Event()
        self._workers: List[threading.Thread] = []
        self._started = False
        if auto_start:
            self.start(num_workers)

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def start(self, num_workers: int = 1) -> None:
        """Start worker threads that drain the queue in FIFO order."""
        with self._lock:
            if self._started:
                return
            self._started = True
            self._stop_event.clear()
            self._workers = [
                threading.Thread(
                    target=self._worker_loop,
                    name=f"job-queue-worker-{i}",
                    daemon=True,
                )
                for i in range(max(1, int(num_workers)))
            ]
            for worker in self._workers:
                worker.start()

    def add_job(self, job_id: str, data: dict) -> str:
        """Add a job to the queue and return its job_id."""
        if not isinstance(job_id, str) or not job_id:
            raise ValueError("job_id must be a non-empty string")
        if not isinstance(data, dict):
            raise TypeError("data must be a dict")

        with self._lock:
            if job_id in self._jobs:
                raise ValueError(f"duplicate job_id: {job_id!r}")
            self._jobs[job_id] = Job(job_id=job_id, data=dict(data))

        self._queue.put(job_id)  # FIFO ordering guaranteed by Queue
        return job_id

    def get_result(self, job_id: str, block: bool = False,
                   timeout: Optional[float] = None) -> Optional[Dict[str, Any]]:
        """
        Return the result dict of a completed job, or None if the job
        is unknown, still pending/running, or failed.
        """
        if not self.wait_for(job_id, block=block, timeout=timeout):
            return None
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job.state is not JobState.COMPLETED:
                return None
            return dict(job.result) if job.result is not None else None

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        """Return full job metadata, or None if unknown."""
        with self._lock:
            job = self._jobs.get(job_id)
            return job.as_dict() if job else None

    def wait_for(self, job_id: str, block: bool = False,
                 timeout: Optional[float] = None) -> bool:
        """Block until job is finished (completed or failed). True if finished."""
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._done:
            while True:
                job = self._jobs.get(job_id)
                if job is None:
                    return False
                if job.state in (JobState.COMPLETED, JobState.FAILED):
                    return True
                if not block:
                    return False
                if deadline is None:
                    self._done.wait(self._poll_timeout)
                else:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        return False
                    self._done.wait(min(remaining, self._poll_timeout))

    def drain(self, timeout: Optional[float] = None) -> bool:
        """Wait until every job is finished. Returns True if all finished."""
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            with self._lock:
                pending = [
                    j for j in self._jobs.values()
                    if j.state in (JobState.PENDING, JobState.STARTED)
                ]
            if not pending:
                return True
            if deadline is not None and time.monotonic() >= deadline:
                return False
            time.sleep(self._poll_timeout)

    def process_all(self) -> None:
        """Process every queued job synchronously (used when no workers run)."""
        while True:
            try:
                job_id = self._queue.get_nowait()
            except queue.Empty:
                return
            self._run_job(job_id)

    def shutdown(self, wait: bool = True, timeout: Optional[float] = None) -> None:
        """Stop the workers. If wait=True, queued jobs are processed first."""
        self._stop_event.set()
        if not wait:
            with self._lock:
                workers, self._workers, self._started = self._workers, [], False
            for worker in workers:
                worker.join(timeout=self._poll_timeout)
            return

        deadline = None if timeout is None else time.monotonic() + timeout
        while self._queue.qsize() > 0:
            with self._lock:
                busy = any(
                    j.state is JobState.STARTED for j in self._jobs.values()
                )
            if deadline is not None and time.monotonic() >= deadline:
                break
            if not busy and self._queue.qsize() == 0:
                break
            time.sleep(self._poll_timeout)

        with self._lock:
            workers, self._workers, self._started = self._workers, [], False
        for worker in workers:
            worker.join(timeout=self._poll_timeout)

    def clear(self) -> int:
        """Drop pending (not yet started) jobs. Returns number removed."""
        removed = 0
        try:
            while True:
                job_id = self._queue.get_nowait()
                with self._lock:
                    job = self._jobs.get(job_id)
                    if job is not None and job.state is JobState.PENDING:
                        job.state = JobState.FAILED
                        job.error = "cancelled"
                        job.finished_at = time.time()
                        removed += 1
        except queue.Empty:
            pass
        with self._done:
            self._done.notify_all()
        return removed

    @property
    def size(self) -> int:
        return self._queue.qsize()

    def stats(self) -> Dict[str, int]:
        with self._lock:
            counts = {state.value: 0 for state in JobState}
            for job in self._jobs.values():
                counts[job.state.value] += 1
            counts["queued"] = self._queue.qsize()
            counts["total"] = len(self._jobs)
            return counts

    def __len__(self) -> int:
        with self._lock:
            return len(self._jobs)

    def __contains__(self, job_id: object) -> bool:
        with self._lock:
            return job_id in self._jobs

    def __enter__(self) -> "JobQueue":
        if not self._started:
            self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.shutdown(wait=True)

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #
    def _worker_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                job_id = self._queue.get(timeout=self._poll_timeout)
            except queue.Empty:
                continue
            try:
                self._run_job(job_id)
            finally:
                self._queue.task_done()

    def _run_job(self, job_id: str) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job.state is not JobState.PENDING:
                return
            job.state = JobState.STARTED
            job.started_at = time.time()

        data = dict(job.data) if job else {}
        try:
            output = self._handler(data)
            if not isinstance(output, dict):
                output = {"value": output}
            with self._done:
                job.state = JobState.COMPLETED
                job.result = dict(output)
                job.error = None
                job.finished_at = time.time()
                self._done.notify_all()
        except Exception as exc:  # noqa: BLE001 - errors are captured per-job
            with self._done:
                job.state = JobState.FAILED
                job.result = None
                job.error = f"{type(exc).__name__}: {exc}"
                job.finished_at = time.time()
                self._done.notify_all()


if __name__ == "__main__":
    def handler(data: Dict[str, Any]) -> Dict[str, Any]:
        return {"task": data.get("task"), "processed": True}

    with JobQueue(num_workers=2, handler=handler) as q:
        job_id = q.add_job("job1", {"task": "process_data"})
        q.add_job("job2", {"task": "more_data"})
        q.drain(timeout=5.0)
        print(job_id, q.get_result("job1"), q.get_result("job2"))
        print(q.stats())