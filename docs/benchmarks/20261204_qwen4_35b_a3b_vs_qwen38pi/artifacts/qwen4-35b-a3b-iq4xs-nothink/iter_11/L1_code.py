from collections import deque


class JobQueue:
    """A basic FIFO job queue that stores jobs and their results."""

    def __init__(self):
        self._queue = deque()          # pending jobs (FIFO)
        self._jobs = {}                # job_id -> job record dict
        self._processing = False       # whether a worker loop is running

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def add_job(self, job_id: str, data: dict) -> str:
        """Add a job to the queue and return its job_id."""
        if job_id in self._jobs:
            raise ValueError(f"Duplicate job_id: {job_id}")

        job = {
            "job_id": job_id,
            "data": data,
            "status": "pending",       # pending | processing | completed | failed
            "result": None,
        }
        self._jobs[job_id] = job
        self._queue.append(job)
        return job_id

    def get_result(self, job_id: str):
        """Return the result dict for a completed job, or None if not ready."""
        job = self._jobs.get(job_id)
        if job is None:
            return None
        if job["status"] == "completed":
            return {"job_id": job_id, "result": job["result"]}
        return None

    def get_status(self, job_id: str) -> str | None:
        """Return the current status of a job."""
        job = self._jobs.get(job_id)
        return job["status"] if job else None

    def process_next(self):
        """Process the next pending job. Returns True if a job was processed."""
        if not self._queue:
            return False

        job = self._queue.popleft()
        job["status"] = "processing"

        try:
            # Default handler – override via set_handler for custom logic
            result = self._handler(job["data"])
            job["result"] = result
            job["status"] = "completed"
        except Exception as exc:
            job["result"] = str(exc)
            job["status"] = "failed"

        return True

    def process_all(self):
        """Process every pending job in FIFO order."""
        while self._queue:
            self.process_next()

    def set_handler(self, handler):
        """Set a callable(data_dict) -> result used to process each job."""
        self._handler = handler

    # ------------------------------------------------------------------ #
    # Properties / helpers
    # ------------------------------------------------------------------ #
    @property
    def pending_count(self) -> int:
        return len(self._queue)

    @property
    def completed_count(self) -> int:
        return sum(1 for j in self._jobs.values() if j["status"] == "completed")

    def __len__(self):
        return len(self._jobs)

    def __contains__(self, job_id: str):
        return job_id in self._jobs

    # ------------------------------------------------------------------ #
    # Default handler (identity – returns the data back as the result)
    # ------------------------------------------------------------------ #
    @staticmethod
    def _handler(data: dict) -> dict:
        return {"status": "ok", "echo": data}


# ---- Example usage ---------------------------------------------------- #
if __name__ == "__main__":
    queue = JobQueue()

    job_id1 = queue.add_job("job1", {"task": "process_data"})
    job_id2 = queue.add_job("job2", {"task": "send_email"})

    print(f"Added: {job_id1}, {job_id2}")
    print(f"Pending: {queue.pending_count}")

    # Process all jobs
    queue.process_all()
    print(f"Completed: {queue.completed_count}")

    result = queue.get_result("job1")
    print(f"Result for job1: {result}")

    result2 = queue.get_result("job2")
    print(f"Result for job2: {result2}")

    # Result before processing returns None
    queue.add_job("job3", {"task": "backup"})
    print(f"Before processing – job3 result: {queue.get_result('job3')}")