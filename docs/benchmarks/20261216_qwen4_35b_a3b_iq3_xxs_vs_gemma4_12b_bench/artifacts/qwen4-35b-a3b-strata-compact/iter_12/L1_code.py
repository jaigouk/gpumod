from __future__ import annotations

import threading
import time
import uuid
from collections import deque
from typing import Callable, Dict, Optional

Handler = Callable[[dict], dict]


class JobQueue:
    """A simple in-memory FIFO job queue with optional background workers."""

    def __init__(self, handler: Optional[Handler] = None, num_workers: int = 0) -> None:
        self._pending: deque[str] = deque()
        self._jobs: Dict[str, dict] = {}
        self._work = threading.Condition()
        self._handler: Handler = handler or self._default_handler
        self._workers: list[threading.Thread] = []
        self._shutdown = False
        if num_workers:
            self.start(num_workers)

    # ------------------------------------------------------------------ public

    @staticmethod
    def _default_handler(data: dict) -> dict:
        return {"status": "completed", "data": dict(data)}

    def add_job(self, job_id: str, data: dict) -> str:
        """Enqueue a job and return its job_id."""
        with self._work:
            if job_id in self._jobs:
                raise ValueError(f"duplicate job_id: {job_id!r}")
            self._jobs[job_id] = {
                "job_id": job_id,
                "data": dict(data),
                "result": None,
                "error": None,
                "done": False,
            }
            self._pending.append(job_id)
            self._work.notify()
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        """Return the result of a completed job (None if unknown or unfinished)."""
        with self._work:
            job = self._jobs.get(job_id)
            if job is None or not job["done"]:
                return None
            return dict(job["result"]) if isinstance(job["result"], dict) else job["result"]

    def wait_for_result(self, job_id: str, timeout: Optional[float] = None) -> dict | None:
        """Block until the job is done and return its result."""
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._work:
            while True:
                job = self._jobs.get(job_id)
                if job is None:
                    return None
                if job["done"]:
                    return dict(job["result"]) if isinstance(job["result"], dict) else job["result"]
                if deadline is None:
                    self._work.wait()
                else:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        return None
                    self._work.wait(remaining)

    def process_next(self, block: bool = True, timeout: Optional[float] = None) -> str | None:
        """Process the oldest job. Returns the job_id, or None if nothing was done."""
        job_id = self._dequeue(block, timeout)
        if job_id is None:
            return None

        job = self._jobs[job_id]
        try:
            result = self._handler(dict(job["data"]))
        except Exception as exc:  # noqa: BLE001
            result = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}

        with self._work:
            job["result"] = result
            job["done"] = True
            self._work.notify_all()
        return job_id

    def run_pending(self) -> int:
        """Drain everything currently queued. Returns the number of jobs processed."""
        processed = 0
        while self.process_next(block=False) is not None:
            processed += 1
        return processed

    def start(self, num_workers: int = 1) -> None:
        with self._work:
            self._shutdown = False
            for i in range(num_workers):
                thread = threading.Thread(
                    target=self._worker_loop, name=f"job-worker-{i}", daemon=True
                )
                self._workers.append(thread)
                thread.start()

    def stop(self, timeout: Optional[float] = None) -> None:
        with self._work:
            self._shutdown = True
            self._work.notify_all()
        for thread in self._workers:
            thread.join(timeout)
        self._workers.clear()

    # ------------------------------------------------------------------ helpers

    @property
    def pending(self) -> int:
        with self._work:
            return len(self._pending)

    def __len__(self) -> int:
        with self._work:
            return len(self._jobs)

    def _dequeue(self, block: bool, timeout: Optional[float]) -> Optional[str]:
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._work:
            while True:
                if self._pending:
                    return self._pending.popleft()
                if not block or self._shutdown:
                    return None
                if deadline is None:
                    self._work.wait()
                else:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        return None
                    self._work.wait(remaining)

    def _worker_loop(self) -> None:
        while True:
            if self.process_next(block=True) is None:
                return


def generate_job_id() -> str:
    return f"job-{uuid.uuid4().hex[:12]}"


if __name__ == "__main__":
    queue = JobQueue(handler=lambda data: {"status": "completed", "echo": data})
    job_id = queue.add_job("job1", {"task": "process_data"})
    queue.add_job("job2", {"task": "send_email"})

    queue.run_pending()

    print(queue.get_result("job1"))
    print(queue.get_result("missing"))