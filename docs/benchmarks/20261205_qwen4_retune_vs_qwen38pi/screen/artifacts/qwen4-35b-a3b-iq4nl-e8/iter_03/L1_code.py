from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Optional


class JobStatus(Enum):
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class Job:
    job_id: str
    data: dict
    status: JobStatus = JobStatus.PENDING
    result: Optional[dict] = None
    error: Optional[str] = None
    created_at: float = field(default_factory=time.time)
    completed_at: Optional[float] = None


class JobQueue:
    """Basic FIFO job queue processed by background worker threads."""

    def __init__(
        self,
        num_workers: int = 1,
        handler: Optional[Callable[[dict], dict]] = None,
    ) -> None:
        self._jobs: dict[str, Job] = {}
        self._pending: "queue.Queue[Job]" = queue.Queue()
        self._lock = threading.Lock()
        self._handler = handler or self._default_handler
        self._workers: list[threading.Thread] = []
        self._stop = threading.Event()

        for _ in range(max(1, num_workers)):
            worker = threading.Thread(target=self._run, daemon=True)
            worker.start()
            self._workers.append(worker)

    @staticmethod
    def _default_handler(data: dict) -> dict:
        return {"status": "completed", "echo": dict(data)}

    def add_job(self, job_id: str, data: dict) -> str:
        with self._lock:
            if job_id in self._jobs:
                raise ValueError(f"duplicate job_id: {job_id!r}")
            job = Job(job_id=job_id, data=dict(data))
            self._jobs[job_id] = job
        self._pending.put(job)  # FIFO ordering guaranteed by the queue
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            if job.status is JobStatus.COMPLETED:
                return job.result
            return None

    def get_status(self, job_id: str) -> JobStatus | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return job.status if job else None

    def wait(self, job_id: str, timeout: Optional[float] = None) -> dict | None:
        deadline = None if timeout is None else time.time() + timeout
        while True:
            result = self.get_result(job_id)
            status = self.get_status(job_id)
            if result is not None or status is JobStatus.FAILED:
                return result
            if deadline is not None and time.time() >= deadline:
                return None
            time.sleep(0.01)

    def pending_count(self) -> int:
        return self._pending.qsize()

    def jobs(self) -> dict[str, Job]:
        with self._lock:
            return dict(self._jobs)

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                job = self._pending.get(timeout=0.05)
            except queue.Empty:
                continue
            try:
                with self._lock:
                    job.status = JobStatus.PROCESSING
                outcome = self._handler(job.data)
                with self._lock:
                    job.result = outcome
                    job.status = JobStatus.COMPLETED
            except Exception as exc:  # noqa: BLE001
                with self._lock:
                    job.result = None
                    job.error = f"{type(exc).__name__}: {exc}"
                    job.status = JobStatus.FAILED
            finally:
                job.completed_at = time.time()
                self._pending.task_done()

    def shutdown(self, wait: bool = True) -> None:
        self._stop.set()
        if wait:
            for worker in self._workers:
                worker.join(timeout=1.0)

    def __enter__(self) -> "JobQueue":
        return self

    def __exit__(self, *exc_info) -> None:
        self.shutdown()


if __name__ == "__main__":
    with JobQueue(num_workers=2) as q:
        q.add_job("job1", {"task": "process_data"})
        q.add_job("job2", {"task": "send_email", "to": "a@b.c"})

        for job_id in ("job1", "job2"):
            print(job_id, q.wait(job_id, timeout=5.0))