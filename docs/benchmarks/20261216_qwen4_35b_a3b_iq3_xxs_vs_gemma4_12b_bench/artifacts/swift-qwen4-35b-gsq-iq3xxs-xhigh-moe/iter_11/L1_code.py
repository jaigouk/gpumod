from __future__ import annotations

import threading
import uuid
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable

DEFAULT_HANDLER: Callable[[dict], dict] = lambda data: {"status": "completed", "echo": data}


@dataclass
class Job:
    job_id: str
    data: dict
    result: dict | None = None
    done: threading.Event = field(default_factory=threading.Event)


class JobQueue:
    def __init__(self, handler: Callable[[dict], dict] | None = None) -> None:
        self._queue: deque[Job] = deque()
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()
        self._wakeup = threading.Event()
        self._running = threading.Event()
        self._running.set()
        self._handler = handler or DEFAULT_HANDLER
        self._worker = threading.Thread(target=self._loop, name="job-queue-worker", daemon=True)
        self._worker.start()

    def add_job(self, job_id: str | None = None, data: dict | None = None) -> str:
        job_id = job_id or uuid.uuid4().hex
        with self._lock:
            if job_id in self._jobs:
                raise ValueError(f"duplicate job_id: {job_id}")
            job = Job(job_id=job_id, data=data or {})
            self._jobs[job_id] = job
            self._queue.append(job)
        self._wakeup.set()
        return job_id

    def get_result(self, job_id: str, timeout: float | None = None) -> dict | None:
        with self._lock:
            job = self._jobs.get(job_id)
        if job is None:
            return None
        job.done.wait(timeout)
        return job.result if job.done.is_set() else None

    def pending(self) -> int:
        with self._lock:
            return len(self._queue)

    def shutdown(self) -> None:
        self._running.clear()
        self._wakeup.set()
        self._worker.join()

    def _loop(self) -> None:
        while self._running.is_set():
            job = self._next()
            if job is None:
                continue
            try:
                job.result = self._handler(job.data)
            except Exception as exc:  # noqa: BLE001
                job.result = {"status": "failed", "error": str(exc)}
            finally:
                job.done.set()

    def _next(self) -> Job | None:
        self._wakeup.wait(0.05)
        self._wakeup.clear()
        with self._lock:
            return self._queue.popleft() if self._queue else None


def __main__():
    queue = JobQueue()
    job_id = queue.add_job("job1", {"task": "process_data"})
    print(queue.get_result(job_id))
    queue.shutdown()


if __name__ == "__main__":
    __main__()