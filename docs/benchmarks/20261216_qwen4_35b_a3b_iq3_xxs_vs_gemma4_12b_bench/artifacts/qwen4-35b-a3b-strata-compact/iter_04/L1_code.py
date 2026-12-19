"""Basic FIFO job queue implementation."""

from collections import deque
from typing import Dict, Optional
import threading
import time
import uuid


class JobQueue:
    """A simple FIFO job queue that stores jobs until they are processed."""

    def __init__(self, processor=None, auto_process: bool = False):
        self._pending = deque()          # queued (unprocessed) jobs
        self._in_progress: Dict[str, dict] = {}
        self._results: Dict[str, dict] = {}
        self._jobs: Dict[str, dict] = {}
        self._lock = threading.Lock()
        self._processor = processor or self._default_processor
        if auto_process:
            self._start_worker()

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def add_job(self, job_id: str, data: dict) -> str:
        """Enqueue a job and return its job_id.

        If a job_id is not supplied (None/empty), one is generated.
        Duplicate job_ids are rejected.
        """
        if not job_id:
            job_id = uuid.uuid4().hex

        with self._lock:
            if job_id in self._jobs:
                raise ValueError(f"Duplicate job_id: {job_id}")

            job = {
                "job_id": job_id,
                "data": dict(data),
                "status": "queued",
            }
            self._jobs[job_id] = job
            self._pending.append(job)
        return job_id

    def get_result(self, job_id: str) -> Optional[dict]:
        """Return the result dict of a completed job, or None if not ready."""
        with self._lock:
            if job_id not in self._jobs:
                return None
            return dict(self._results.get(job_id)) if job_id in self._results else None

    def is_done(self, job_id: str) -> bool:
        """True once a result is available for the job."""
        with self._lock:
            return job_id in self._results

    def status(self, job_id: str) -> str:
        """One of: 'queued', 'running', 'done', 'failed' (or 'unknown')."""
        with self._lock:
            return self._jobs.get(job_id, {}).get("status", "unknown")

    # ------------------------------------------------------------------ #
    # Processing
    # ------------------------------------------------------------------ #
    def process_next(self) -> bool:
        """Pop the oldest job and process it. Returns True if a job ran."""
        with self._lock:
            if not self._pending:
                return False
            job = self._pending.popleft()
            job["status"] = "running"
            self._in_progress[job["job_id"]] = job

        try:
            result = self._processor(dict(job["data"]))
        except Exception as exc:
            result = {"error": str(exc), "status": "failed"}

        with self._lock:
            self._results[job["job_id"]] = result
            job["status"] = "done"
            self._in_progress.pop(job["job_id"], None)
        return True

    def process_all(self) -> int:
        """Process every queued job in FIFO order. Returns count processed."""
        count = 0
        while self.process_next():
            count += 1
        return count

    def drain(self, timeout: float | None = None) -> Dict[str, dict]:
        """Block (up to timeout) until all jobs are done, then return results."""
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            self.process_all()
            with self._lock:
                if not self._pending and not self._in_progress:
                    return dict(self._results)
            if deadline is not None and time.monotonic() > deadline:
                return dict(self._results)
            time.sleep(0.01)

    def __len__(self) -> int:
        with self._lock:
            return len(self._pending)

    def pending_ids(self) -> list:
        with self._lock:
            return [job["job_id"] for job in self._pending]

    # ------------------------------------------------------------------ #
    # Background worker (optional)
    # ------------------------------------------------------------------ #
    def _start_worker(self):
        def loop():
            while True:
                if self.process_next():
                    continue
                time.sleep(0.01)
        threading.Thread(target=loop, daemon=True).start()

    # ------------------------------------------------------------------ #
    # Default no-op processor
    # ------------------------------------------------------------------ #
    @staticmethod
    def _default_processor(data: dict) -> dict:
        return {"received": data, "status": "done"}


if __name__ == "__main__":
    queue = JobQueue()

    job_id = queue.add_job("job1", {"task": "process_data"})
    print(queue.get_result(job_id))          # None -> not processed yet

    queue.process_all()
    print(queue.get_result(job_id))          # {'received': {...}, 'status': 'done'}

    queue.add_job("job2", {"task": "a"})
    queue.add_job("job3", {"task": "b"})
    queue.process_next()
    print(queue.pending_ids())               # ['job3']