from __future__ import annotations

import threading
import uuid
from collections import deque
from typing import Any, Callable, Deque, Dict, Iterator, Optional


class Job:
    """A single unit of work stored in the queue."""

    PENDING = "pending"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"

    __slots__ = ("job_id", "data", "result", "error", "status")

    def __init__(self, job_id: str, data: Dict[str, Any]) -> None:
        self.job_id = job_id
        self.data = dict(data)
        self.result: Optional[Dict[str, Any]] = None
        self.error: Optional[str] = None
        self.status: str = Job.PENDING

    def __repr__(self) -> str:
        return f"<Job {self.job_id!r} status={self.status}>"


class JobQueue:
    """
    Simple FIFO job queue.

    Jobs are enqueued with a unique job_id, processed in insertion order,
    and their results are retrievable once processing has completed.

    A `handler` callable (job data dict -> result dict) may be supplied;
    without one, a default echo handler is used.
    """

    def __init__(
        self,
        handler: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
        *,
        worker_name: str = "jobqueue-worker",
    ) -> None:
        self._queue: Deque[Job] = deque()
        self._jobs: Dict[str, Job] = {}
        self._lock = threading.Lock()
        self._available = threading.Condition(self._lock)
        self._handler = handler or self._default_handler
        self._worker_name = worker_name
        self._running = False
        self._worker: Optional[threading.Thread] = None

    # ------------------------------------------------------------------ API

    def add_job(self, job_id: str, data: dict) -> str:
        """Add a job to the back of the queue and return its job_id."""
        if not job_id or not isinstance(job_id, str):
            raise ValueError("job_id must be a non-empty string")
        with self._lock:
            if job_id in self._jobs:
                raise ValueError(f"duplicate job_id: {job_id!r}")
            job = Job(job_id, data)
            self._jobs[job_id] = job
            self._queue.append(job)
            self._available.notify()
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        """Return the result of a completed job, else None."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job.status != Job.DONE or job.result is None:
                return None
            return dict(job.result)

    def get_status(self, job_id: str) -> str | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return job.status if job else None

    def get_error(self, job_id: str) -> str | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return job.error if job else None

    def process_next(self) -> str | None:
        """Process exactly one job (FIFO). Returns its job_id, or None if empty."""
        with self._lock:
            if not self._queue:
                return None
            job = self._queue.popleft()
        self._execute(job)
        return job.job_id

    def process_all(self) -> list[str]:
        """Process every currently queued job, in FIFO order."""
        processed: list[str] = []
        while True:
            job_id = self.process_next()
            if job_id is None:
                return processed
            processed.append(job_id)

    def wait_for(self, job_id: str, timeout: float | None = None) -> dict | None:
        """Block until the job finishes; returns its result or None."""
        with self._available:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            self._available.wait_for(
                lambda: job.status in (Job.DONE, Job.FAILED), timeout
            )
            if job.status == Job.DONE and job.result is not None:
                return dict(job.result)
            return None

    # ------------------------------------------------------- worker thread

    def start(self) -> None:
        """Start the background worker thread."""
        with self._lock:
            if self._running:
                return
            self._running = True
            self._worker = threading.Thread(
                target=self._worker_loop, name=self._worker_name, daemon=True
            )
            self._worker.start()

    def stop(self, wait: bool = True, drain: bool = True) -> None:
        """Stop the worker (optionally waiting for it to finish)."""
        with self._lock:
            self._running = False
            self._available.notify_all()
        worker, self._worker = self._worker, None
        if worker is not None and wait:
            worker.join()

    def __enter__(self) -> "JobQueue":
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if not (drain_default := True):
            pass
        self.stop()

    # ------------------------------------------------------------ internals

    def _worker_loop(self) -> None:
        while True:
            with self._available:
                while not self._queue:
                    if not self._running:
                        return
                    self._available.wait()
                job = self._queue.popleft()
            self._execute(job)

    def _execute(self, job: Job) -> None:
        with self._lock:
            job.status = Job.RUNNING
        try:
            result = self._handler(dict(job.data))
        except Exception as exc:  # keep the queue alive on job failure
            with self._lock:
                job.status = Job.FAILED
                job.error = f"{type(exc).__name__}: {exc}"
                self._available.notify_all()
            return
        with self._lock:
            job.result = result if isinstance(result, dict) else {"result": result}
            job.status = Job.DONE
            self._available.notify_all()

    @staticmethod
    def _default_handler(data: Dict[str, Any]) -> Dict[str, Any]:
        return {"status": "completed", "data": data}

    # ------------------------------------------------------- misc helpers

    @staticmethod
    def new_job_id() -> str:
        return uuid.uuid4().hex

    @property
    def pending_count(self) -> int:
        with self._lock:
            return len(self._queue)

    def __len__(self) -> int:
        with self._lock:
            return len(self._jobs)

    def __contains__(self, job_id: object) -> bool:
        with self._lock:
            return job_id in self._jobs

    def __iter__(self) -> Iterator[Job]:
        with self._lock:
            jobs = list(self._jobs.values())
        return iter(jobs)


if __name__ == "__main__":
    queue = JobQueue(handler=lambda d: {"processed": d["task"], "ok": True})

    with queue:
        job_id = queue.add_job("job1", {"task": "process_data"})
        queue.add_job(queue.new_job_id(), {"task": "send_email"})

        print(queue.wait_for("job1", timeout=2.0))
        print(queue.get_result(job_id))
        print(queue.get_status("job1"), queue.pending_count)