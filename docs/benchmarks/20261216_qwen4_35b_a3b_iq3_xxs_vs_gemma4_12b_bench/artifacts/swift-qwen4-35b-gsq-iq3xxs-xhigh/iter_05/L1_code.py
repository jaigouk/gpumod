from __future__ import annotations

import threading
from collections import deque
from typing import Callable, Dict, Optional


class JobQueue:
    """Minimal FIFO job queue with id -> result lookup."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"

    def __init__(self, handler: Optional[Callable[[dict], dict]] = None) -> None:
        self._queue: deque[str] = deque()          # FIFO of job_ids awaiting work
        self._payloads: Dict[str, dict] = {}       # job_id -> input data
        self._results: Dict[str, dict] = {}        # job_id -> result (completed only)
        self._status: Dict[str, str] = {}          # job_id -> status string
        self._lock = threading.Lock()
        self._handler = handler or (lambda data: {"status": "ok", "echo": data})

    # ---------------- producer ----------------

    def add_job(self, job_id: str, data: dict) -> str:
        with self._lock:
            if job_id in self._payloads:
                raise ValueError(f"duplicate job_id: {job_id}")
            self._payloads[job_id] = data
            self._status[job_id] = self.PENDING
            self._queue.append(job_id)
        return job_id

    # ---------------- consumer ----------------

    def get_result(self, job_id: str) -> dict | None:
        with self._lock:
            return self._results.get(job_id)

    def process_next(self) -> Optional[str]:
        """Run the oldest queued job. Returns its job_id, or None if empty."""
        with self._lock:
            if not self._queue:
                return None
            job_id = self._queue.popleft()
            self._status[job_id] = self.RUNNING
            payload = self._payloads[job_id]

        try:
            result = self._handler(payload)
        except Exception as exc:
            with self._lock:
                self._status[job_id] = self.FAILED
                self._results[job_id] = {"status": "error", "error": str(exc)}
            return job_id

        with self._lock:
            self._status[job_id] = self.COMPLETED
            self._results[job_id] = result
        return job_id

    def process_all(self) -> int:
        count = 0
        while True:
            with self._lock:
                if not self._queue:
                    return count
            self.process_next()
            count += 1

    # ---------------- introspection ----------------

    def status(self, job_id: str) -> Optional[str]:
        with self._lock:
            return self._status.get(job_id)

    def pending_count(self) -> int:
        with self._lock:
            return len(self._queue)

    def __len__(self) -> int:
        with self._lock:
            return len(self._payloads)


if __name__ == "__main__":
    queue = JobQueue()
    queue.add_job("job1", {"task": "process_data"})
    queue.add_job("job2", {"task": "send_email"})
    queue.process_all()
    print(queue.get_result("job1"))
    print(queue.get_result("job2"))
    print(queue.get_result("missing"))