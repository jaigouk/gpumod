from collections import deque
from typing import Callable, Dict, Optional


class JobQueue:
    """A simple FIFO job queue."""

    def __init__(self) -> None:
        self._pending: deque = deque()          # job_ids waiting to be processed
        self._jobs: Dict[str, dict] = {}        # job_id -> record
        self._results: Dict[str, dict] = {}     # job_id -> result

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def add_job(self, job_id: str, data: dict) -> str:
        """Add a job to the queue (FIFO) and return its job_id."""
        if job_id in self._jobs:
            raise ValueError(f"Duplicate job_id: {job_id!r}")
        if not isinstance(data, dict):
            raise TypeError("data must be a dict")

        self._jobs[job_id] = {"job_id": job_id, "data": dict(data), "status": "pending"}
        self._pending.append(job_id)
        return job_id

    def get_result(self, job_id: str) -> Optional[dict]:
        """Return the result of a completed job, or None if not available."""
        record = self._jobs.get(job_id)
        if record is None or record["status"] != "completed":
            return None
        return self._results.get(job_id)

    # ------------------------------------------------------------------ #
    # Processing helpers
    # ------------------------------------------------------------------ #
    def next_job(self) -> Optional[dict]:
        """Pop the next pending job in FIFO order."""
        while self._pending:
            job_id = self._pending.popleft()
            record = self._jobs[job_id]
            record["status"] = "processing"
            return record
        return None

    def complete_job(self, job_id: str, result: dict) -> None:
        """Mark a job completed and store its result."""
        record = self._jobs.get(job_id)
        if record is None:
            raise KeyError(f"Unknown job_id: {job_id!r}")
        record["status"] = "completed"
        self._results[job_id] = result

    def run(self, handler: Callable[[dict], dict]) -> None:
        """Process every pending job in FIFO order using `handler`."""
        while True:
            job = self.next_job()
            if job is None:
                break
            self.complete_job(job["job_id"], handler(dict(job["data"])))

    # ------------------------------------------------------------------ #
    # Introspection
    # ------------------------------------------------------------------ #
    def __len__(self) -> int:
        return len(self._pending)

    def __contains__(self, job_id: object) -> bool:
        return job_id in self._jobs