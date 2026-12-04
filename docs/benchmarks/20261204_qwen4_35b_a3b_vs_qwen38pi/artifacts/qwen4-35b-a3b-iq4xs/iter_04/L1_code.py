from collections import deque
from typing import Any


class JobQueue:
    def __init__(self):
        self._queue: deque[tuple[str, dict]] = deque()
        self._results: dict[str, dict] = {}

    def add_job(self, job_id: str, data: dict) -> str:
        """Add a job to the end of the queue. Returns the job_id."""
        if job_id in self._results or any(jid == job_id for jid, _ in self._queue):
            raise ValueError(f"Duplicate job_id: {job_id}")
        self._queue.append((job_id, data))
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        """Return the result dict of a completed job, or None if not ready."""
        return self._results.get(job_id)

    def process_next(self, handler=None) -> tuple[str, dict] | None:
        """Pop the oldest job and compute/store its result.

        If `handler` is given it is called as handler(data) -> dict,
        otherwise a default result dict is stored.
        Returns (job_id, result) or None if the queue is empty.
        """
        if not self._queue:
            return None
        job_id, data = self._queue.popleft()
        result = handler(data) if handler else {"job_id": job_id, "status": "completed"}
        self._results[job_id] = result
        return job_id, result

    def process_all(self, handler=None) -> dict[str, dict]:
        """Process every job in the queue in FIFO order."""
        while self._queue:
            self.process_next(handler)
        return self._results

    @property
    def size(self) -> int:
        return len(self._queue)