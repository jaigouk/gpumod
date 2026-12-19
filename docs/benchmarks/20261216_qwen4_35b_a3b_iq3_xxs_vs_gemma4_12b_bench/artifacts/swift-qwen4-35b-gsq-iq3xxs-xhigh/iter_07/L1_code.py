from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

PENDING = "pending"
RUNNING = "running"
COMPLETED = "completed"
FAILED = "failed"


@dataclass
class Job:
    job_id: str
    data: Dict
    status: str = PENDING
    result: Optional[Dict] = None
    error: Optional[str] = None


class JobQueue:
    """Simple FIFO job queue with internal job storage."""

    def __init__(
        self,
        handler: Optional[Callable[[Dict], Dict]] = None,
        num_workers: int = 0,
        auto_start: bool = False,
    ) -> None:
        self._queue: deque[Job] = deque()
        self._jobs: Dict[str, Job] = {}
        self._lock = threading.Lock()
        self._work = threading.Condition(self._lock)
        self._handler = handler or self._default_handler
        self._workers: List[threading.Thread] = []
        self._num_workers = num_workers
        self._stopping = False
        if auto_start:
            self.start()

    # ------------------------------------------------------------------ API

    def add_job(self, job_id: str, data: Dict) -> str:
        with self._work:
            if job_id in self._jobs:
                raise ValueError(f"duplicate job_id: {job_id}")
            job = Job(job_id=job_id, data=dict(data))
            self._jobs[job_id] = job
            self._queue.append(job)
            self._work.notify_all()
            return job_id

    def get_result(self, job_id: str) -> dict | None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job.status != COMPLETED:
                return None
            return dict(job.result or {})

    def get_status(self, job_id: str) -> str | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return job.status if job else None

    # ------------------------------------------------------------ processing

    def process_next(self) -> Optional[Dict]:
        """Process the oldest pending job, if any. Returns its result."""
        with self._lock:
            if not self._queue:
                return None
            job = self._queue.popleft()
            job.status = RUNNING
        return self._execute(job)

    def process_pending(self) -> List[Dict]:
        results: List[Dict] = []
        while True:
            result = self.process_next()
            if result is None:
                break
            results.append(result)
        return results

    def wait_for_all(self, timeout: float | None = None) -> bool:
        """Block until every queued job reaches a terminal state."""
        with self._work:
            return self._work.wait_for(self._all_done, timeout)

    def _execute(self, job: Job) -> Dict:
        try:
            result = self._handler(job.data) or {}
        except Exception as exc:  # noqa: BLE001
            job.status = FAILED
            job.error = f"{type(exc).__name__}: {exc}"
            job.result = None
        else:
            job.status = COMPLETED
            job.result = dict(result)
            job.error = None
        with self._work:
            self._work.notify_all()
        return job.result or {}

    # -------------------------------------------------------------- workers

    def start(self) -> None:
        with self._lock:
            if self._workers:
                return
            self._stopping = False
            for _ in range(self._num_workers):
                worker = threading.Thread(target=self._worker_loop, daemon=True)
                self._workers.append(worker)
                worker.start()

    def stop(self) -> None:
        with self._work:
            self._stopping = True
            self._work.notify_all()
        for worker in self._workers:
            worker.join()
        self._workers.clear()

    def _worker_loop(self) -> None:
        while True:
            with self._work:
                if self._stopping:
                    return
                if not self._queue:
                    self._work.wait()
                    if self._stopping:
                        return
                job = self._queue.popleft()
                job.status = RUNNING
            self._execute(job)

    # ------------------------------------------------------------- internals

    def _all_done(self) -> bool:
        return all(
            job.status in (COMPLETED, FAILED)
            for job in self._queue
        ) and all(
            job.status in (COMPLETED, FAILED)
            for job in self._jobs.values()
            if job.status in (RUNNING,)
        ) and not any(job.status == RUNNING for job in self._jobs.values())

    @staticmethod
    def _default_handler(data: Dict) -> Dict:
        return {"echo": data}

    def __len__(self) -> int:
        with self._lock:
            return len(self._queue)