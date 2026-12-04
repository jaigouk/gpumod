from collections import deque


class JobQueue:
    """A basic FIFO job queue with result storage."""

    def __init__(self):
        self._queue = deque()       # pending jobs waiting to be processed
        self._results = {}          # completed job results keyed by job_id
        self._job_data = {}         # original job data keyed by job_id

    def add_job(self, job_id: str, data: dict) -> str:
        """Add a job to the queue and return its job_id."""
        if job_id in self._results or any(j["job_id"] == job_id for j in self._queue):
            raise ValueError(f"Job with id '{job_id}' already exists.")
        job = {"job_id": job_id, "data": data}
        self._queue.append(job)
        self._job_data[job_id] = data
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        """Return the result of a completed job, or None if not yet available."""
        return self._results.get(job_id)

    def process_next(self, handler=None) -> dict | None:
        """Pop the next job from the queue and process it.

        Args:
            handler: Optional callable that takes job data (dict) and returns a result dict.
                     If None, a default echo handler is used.

        Returns:
            The result dict for the processed job, or None if the queue is empty.
        """
        if not self._queue:
            return None

        job = self._queue.popleft()
        job_id = job["job_id"]
        data = job["data"]

        if handler is not None:
            result = handler(data)
        else:
            # Default handler simply echoes the input data back.
            result = {"job_id": job_id, "status": "completed", "output": data}

        self._results[job_id] = result
        return result

    def process_all(self, handler=None) -> dict[str, dict]:
        """Process every job currently in the queue.

        Args:
            handler: Optional callable applied to each job's data.

        Returns:
            A mapping of job_id -> result for all processed jobs.
        """
        results = {}
        while self._queue:
            result = self.process_next(handler)
            if result is not None:
                job_id = result.get("job_id") or next(iter(result))
                results[result["job_id"]] = result
        return results

    def pending_count(self) -> int:
        """Return the number of jobs still waiting in the queue."""
        return len(self._queue)

    def __len__(self) -> int:
        return self.pending_count() + len(self._results)