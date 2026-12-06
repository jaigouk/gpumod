import threading
from collections import deque


class Job:
    """A single queued job."""

    __slots__ = ("job_id", "data")

    def __init__(self, job_id: str, data: dict):
        self.job_id = job_id
        self.data = data

    def __repr__(self):
        return f"Job(job_id={self.job_id!r}, data={self.data!r})"


class JobQueue:
    """Basic FIFO job queue.

    Jobs are stored internally in insertion order and can be processed with
    `process_next`/`process_all` (optionally with a handler callable).
    Completed job results are retrievable via `get_result`.
    """

    def __init__(self):
        self._queue: deque[Job] = deque()
        self._results: dict[str, dict] = {}
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ API

    def add_job(self, job_id: str, data: dict) -> str:
        """Add a job to the queue. Returns the job_id."""
        with self._lock:
            if job_id in self._results or any(j.job_id == job_id for j in self._queue):
                raise ValueError(f"Duplicate job_id: {job_id!r}")
            self._queue.append(Job(job_id, data))
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        """Return the result of a completed job, or None if not done/unknown."""
        with self._lock:
            return self._results.get(job_id)

    # ------------------------------------------------------------ processing

    def process_next(self, handler=None) -> tuple[str, dict] | None:
        """Process the oldest pending job. Returns (job_id, result) or None."""
        with self._lock:
            if not self._queue:
                return None
            job = self._queue.popleft()

        result = handler(job.data) if handler else {"job_id": job.job_id, "status": "done"}
        if result is None:
            result = {}

        with self._lock:
            self._results[job.job_id] = result
        return job.job_id, result

    def process_all(self, handler=None) -> int:
        """Process every pending job (FIFO). Returns the number processed."""
        count = 0
        while self.process_next(handler) is not None:
            count += 1
        return count

    # -------------------------------------------------------------- helpers

    @property
    def pending_count(self) -> int:
        with self._lock:
            return len(self._queue)

    def is_empty(self) -> bool:
        return self.pending_count == 0

    def result_count(self) -> int:
        with self._lock:
            return len(self._results)

    def __len__(self) -> int:
        return self.pending_count

    def __repr__(self) -> str:
        return f"JobQueue(pending={self.pending_count}, results={self.result_count()})"


if __name__ == "__main__":
    def handler(data: dict) -> dict:
        return {"task": data.get("task"), "status": "done"}

    queue = JobQueue()
    queue.add_job("job1", {"task": "process_data"})
    queue.add_job("job2", {"task": "send_email"})

    queue.process_all(handler)

    print(queue.get_result("job1"))
    print(queue.get_result("job2"))
    print(queue.get_result("unknown"))