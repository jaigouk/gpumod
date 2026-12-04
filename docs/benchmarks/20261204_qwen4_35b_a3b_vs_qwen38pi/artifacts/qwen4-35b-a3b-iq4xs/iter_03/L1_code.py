from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Deque, Dict, Optional

Handler = Callable[[dict], Any]


class JobStatus(Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class Job:
    job_id: str
    data: dict
    status: JobStatus = JobStatus.PENDING
    result: Optional[dict] = None
    error: Optional[str] = None
    attempts: int = 0


class JobQueue:
    """Minimal FIFO job queue with an optional background worker thread."""

    def __init__(
        self,
        handler: Optional[Handler] = None,
        start_worker: bool = False,
        name: str = "job-queue-worker",
    ) -> None:
        self._queue: Deque[str] = deque()
        self._jobs: Dict[str, Job] = {}
        self._handler = handler
        self._name = name

        self._lock = threading.RLock()
        self._not_empty = threading.Condition(self._lock)
        self._not_idle = threading.Condition(self._lock)
        self._running = 0
        self._shutdown = False

        self._worker: Optional[threading.Thread] = None
        if handler is not None and start_worker:
            self.start()

    # ------------------------------------------------------------------ API

    def add_job(self, job_id: str, data: dict) -> str:
        """Enqueue a job (FIFO). Returns the job_id."""
        with self._lock:
            if job_id in self._jobs:
                raise ValueError(f"duplicate job_id: {job_id!r}")
            self._jobs[job_id] = Job(job_id=job_id, data=dict(data or {}))
            self._queue.append(job_id)
            self._not_empty.notify()
            return job_id

    def get_result(self, job_id: str) -> dict | None:
        """Return the result dict of a completed job, else None."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job.status is not JobStatus.COMPLETED:
                return None
            return job.result

    def get_job(self, job_id: str) -> Optional[Job]:
        with self._lock:
            return self._jobs.get(job_id)

    def get_status(self, job_id: str) -> Optional[JobStatus]:
        with self._lock:
            job = self._jobs.get(job_id)
            return job.status if job else None

    def process_next(self) -> Optional[Job]:
        """Process the oldest pending job; returns the job or None if empty."""
        with self._lock:
            if not self._queue:
                return None
            job = self._jobs[self._queue.popleft()]
            job.status = JobStatus.RUNNING
            job.attempts += 1
            self._running += 1

        try:
            output = self._handler(job.data) if self._handler else {"job_id": job.job_id, "data": job.data}
            if not isinstance(output, dict):
                output = {"result": output}
        except Exception as exc:  # noqa: BLE001
            with self._lock:
                job.status = JobStatus.FAILED
                job.error = f"{type(exc).__name__}: {exc}"
            return job
        finally:
            with self._lock:
                self._running -= 1
                self._not_idle.notify_all()

        with self._lock:
            job.result = output
            job.status = JobStatus.COMPLETED
        return job

    def process_all(self) -> list[Job]:
        """Drain the queue, processing every pending job in FIFO order."""
        processed: list[Job] = []
        while True:
            job = self.process_next()
            if job is None:
                return processed
            processed.append(job)

    def results(self) -> Dict[str, dict]:
        with self._lock:
            return {
                j.job_id: j.result
                for j in self._jobs.values()
                if j.status is JobStatus.COMPLETED
            }

    def wait_for_idle(self, timeout: Optional[float] = None) -> bool:
        """Block until no jobs are pending or running. True if idle."""
        with self._lock:
            return self._not_idle.wait_for(
                lambda: not self._queue and self._running == 0, timeout
            )

    # -------------------------------------------------------- worker thread

    def start(self) -> threading.Thread:
        with self._lock:
            if self._worker is not None and self._worker.is_alive():
                return self._worker
            self._shutdown = False
            self._worker = threading.Thread(
                target=self._run, name=self._name, daemon=True
            )
            self._worker.start()
            return self._worker

    def stop(self, timeout: Optional[float] = None) -> None:
        with self._lock:
            self._shutdown = True
            self._not_empty.notify_all()
        worker, self._worker = self._worker, None
        if worker is not None:
            worker.join(timeout)

    def _run(self) -> None:
        while True:
            with self._lock:
                while not self._queue and not self._shutdown:
                    self._not_empty.wait()
                if self._shutdown:
                    return
            self.process_next()

    # ---------------------------------------------------------- dunder/misc

    @property
    def pending_count(self) -> int:
        with self._lock:
            return len(self._queue)

    @property
    def size(self) -> int:
        with self._lock:
            return len(self._jobs)

    def __len__(self) -> int:
        return self.pending_count

    def __contains__(self, job_id: object) -> bool:
        with self._lock:
            return job_id in self._jobs

    def __repr__(self) -> str:
        return (
            f"<JobQueue pending={self.pending_count} "
            f"total={self.size} running={self._running}>"
        )