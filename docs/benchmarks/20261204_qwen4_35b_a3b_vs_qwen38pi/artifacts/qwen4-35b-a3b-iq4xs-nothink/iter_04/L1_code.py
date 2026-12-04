from collections import deque


class Job:
    """Represents a single job in the queue."""

    def __init__(self, job_id: str, data: dict):
        self.job_id = job_id
        self.data = data
        self.status = "pending"  # pending | processing | completed | failed
        self.result = None
        self.error = None


class JobQueue:
    """A basic FIFO job queue."""

    def __init__(self):
        self._queue = deque()
        self._jobs = {}  # job_id -> Job

    def add_job(self, job_id: str, data: dict) -> str:
        """Add a job to the queue. Returns the job_id."""
        if job_id in self._jobs:
            raise ValueError(f"Job with id '{job_id}' already exists.")
        job = Job(job_id, data)
        self._queue.append(job)
        self._jobs[job_id] = job
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        """Get the result of a completed job. Returns None if not yet done."""
        job = self._jobs.get(job_id)
        if job is None or job.status != "completed":
            return None
        return job.result

    def get_status(self, job_id: str) -> str | None:
        """Get the current status of a job."""
        job = self._jobs.get(job_id)
        return job.status if job else None

    def process_next(self, handler=None) -> Job | None:
        """Process the next job in FIFO order.

        Args:
            handler: A callable that takes job.data and returns a result dict.
                     If None, a default echo handler is used.
        """
        if not self._queue:
            return None

        job = self._queue.popleft()
        job.status = "processing"

        try:
            if handler:
                job.result = handler(job.data)
            else:
                # Default handler: echo back the data
                job.result = {"status": "completed", "echo": job.data}
            job.status = "completed"
        except Exception as e:
            job.error = str(e)
            job.status = "failed"

        return job

    def process_all(self, handler=None) -> list[Job]:
        """Process all jobs in the queue. Returns list of processed jobs."""
        processed = []
        while self._queue:
            processed.append(self.process_next(handler))
        return processed

    @property
    def size(self) -> int:
        """Number of pending jobs in the queue."""
        return len(self._queue)

    def __len__(self) -> int:
        return len(self._jobs)

    def __repr__(self) -> str:
        return (
            f"JobQueue(pending={self.size}, "
            f"total={len(self._jobs)})"
        )


# --- Example usage ---
if __name__ == "__main__":
    queue = JobQueue()

    # Add jobs
    job_id1 = queue.add_job("job1", {"task": "process_data", "payload": [1, 2, 3]})
    job_id2 = queue.add_job("job2", {"task": "send_email", "to": "user@example.com"})

    print(f"Queue: {queue}")
    print(f"Result before processing: {queue.get_result('job1')}")

    # Process jobs
    queue.process_next()
    queue.process_next()

    print(f"Queue: {queue}")
    print(f"Result for job1: {queue.get_result('job1')}")
    print(f"Result for job2: {queue.get_result('job2')}")