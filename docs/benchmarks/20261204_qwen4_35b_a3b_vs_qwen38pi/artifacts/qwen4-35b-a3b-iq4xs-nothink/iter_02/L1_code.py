from collections import deque
from typing import Any


class Job:
    """Represents a single job in the queue."""

    def __init__(self, job_id: str, data: dict):
        self.job_id = job_id
        self.data = data
        self.result: dict | None = None
        self.status: str = "pending"  # pending, processing, completed, failed

    def __repr__(self) -> str:
        return f"Job(job_id={self.job_id!r}, status={self.status!r})"


class JobQueue:
    """A basic FIFO job queue with result storage."""

    def __init__(self):
        self._queue: deque[Job] = deque()
        self._results: dict[str, dict | None] = {}
        self._jobs: dict[str, Job] = {}

    def add_job(self, job_id: str, data: dict) -> str:
        """Add a job to the queue and return its job_id."""
        if job_id in self._jobs:
            raise ValueError(f"Job with id '{job_id}' already exists.")

        job = Job(job_id, data)
        self._queue.append(job)
        self._jobs[job_id] = job
        self._results[job_id] = None
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        """Return the result of a completed job, or None if not yet available."""
        if job_id not in self._jobs:
            raise KeyError(f"Job '{job_id}' not found.")
        return self._results[job_id]

    def process_next(self, handler=None) -> Job | None:
        """Process the next job in FIFO order.

        Args:
            handler: Optional callable that takes a job's data dict and returns
                     a result dict. If None, a default echo handler is used.
        Returns:
            The processed Job, or None if the queue is empty.
        """
        if self._queue is None or len(self._queue) == 0:
            return None

        job = self._queue.popleft()
        job.status = "processing"

        try:
            if handler is not None:
                job.result = handler(job.data)
            else:
                # Default handler: simply echo back the data with metadata.
                job.result = {
                    "job_id": job.job_id,
                    "echo": job.data,
                    "status": "completed",
                }
            job.status = "completed"
        except Exception as exc:
            job.status = "failed"
            job.result = {"error": str(exc)}

        self._results[job.job_id] = job.result
        return job

    def process_all(self, handler=None) -> list[Job]:
        """Process every job currently in the queue. Returns processed jobs."""
        processed: list[Job] = []
        while len(self._queue) > 0:
            job = self.process_next(handler)
            if job is not None:
                processed.append(job)
        return processed

    def pending_count(self) -> int:
        """Return the number of jobs waiting in the queue."""
        return len(self._queue)

    def get_status(self, job_id: str) -> str:
        """Return the current status of a job."""
        if job_id not in self._jobs:
            raise KeyError(f"Job '{job_id}' not found.")
        return self._jobs[job_id].status


if __name__ == "__main__":
    queue = JobQueue()

    # Add some jobs.
    queue.add_job("job1", {"task": "process_data"})
    queue.add_job("job2", {"task": "send_email"})
    queue.add_job("job3", {"task": "generate_report"})

    print(f"Pending: {queue.pending_count()}")  # 3

    # Process all jobs with the default handler.
    processed = queue.process_all()
    for job in processed:
        print(job, "->", queue.get_result(job.job_id))

    print(f"Pending: {queue.pending_count()}")  # 0

    # Process with a custom handler.
    def double_handler(data: dict) -> dict:
        return {"doubled": {k: v * 2 for k, v in data.items()}}

    queue.add_job("job4", {"value": 21})
    job = queue.process_next(handler=double_handler)
    print(f"Custom result: {queue.get_result(job.job_id)}")