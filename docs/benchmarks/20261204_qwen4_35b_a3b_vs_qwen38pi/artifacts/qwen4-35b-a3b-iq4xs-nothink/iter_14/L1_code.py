from collections import deque
import threading


class JobQueue:
    """A basic FIFO job queue with result storage."""

    def __init__(self):
        self._queue = deque()          # jobs waiting to be processed
        self._results = {}             # completed job results
        self._lock = threading.Lock()  # thread safety

    def add_job(self, job_id: str, data: dict) -> str:
        """Add a job to the queue. Returns the job_id."""
        if job_id in self._results or any(j["job_id"] == job_id for j in self._queue):
            raise ValueError(f"Duplicate job_id: {job_id}")
        with self._lock:
            self._queue.append({"job_id": job_id, "data": data})
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        """Return the result of a completed job, or None if not yet available."""
        with self._lock:
            return self._results.get(job_id)

    def process_next(self, handler=None) -> dict | None:
        """Pop and process the next job.  Returns the result dict or None if empty.

        If *handler* is provided it is called as `handler(data)` and its return
        value becomes the job result.  Otherwise a default echo-style result is
        produced.
        """
        with self._lock:
            if not self._queue:
                return None
            job = self._queue.popleft()

        data = job["data"]
        if handler is not None:
            result = {"job_id": job["job_id"], "status": "completed", "result": handler(data)}
        else:
            result = {"job_id": job["job_id"], "status": "completed", "result": data}

        with self._lock:
            self._results[job["job_id"]] = result
        return result

    def process_all(self, handler=None):
        """Process every job currently in the queue."""
        while True:
            with self._lock:
                if not self._queue:
                    break
            self.process_next(handler)

    @property
    def pending_count(self) -> int:
        return len(self._queue)