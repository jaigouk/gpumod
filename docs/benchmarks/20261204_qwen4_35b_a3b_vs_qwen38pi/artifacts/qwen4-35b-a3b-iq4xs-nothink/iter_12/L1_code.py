from collections import deque
import uuid


class Job:
    """Represents a single job in the queue."""

    def __init__(self, job_id: str, data: dict):
        self.job_id = job_id
        self.data = data
        self.status = "pending"  # pending, processing, completed, failed
        self.result = None


class JobQueue:
    """A basic FIFO job queue."""

    def __init__(self, processor=None):
        self._queue = deque()
        self._jobs = {}          # job_id -> Job object
        self._results = {}       # job_id -> result dict
        self._processor = processor  # optional callable to process jobs

    def add_job(self, job_id: str, data: dict) -> str:
        """Add a job to the queue and return its job_id."""
        if job_id in self._jobs:
            raise ValueError(f"Job with id '{job_id}' already exists.")

        job = Job(job_id, data)
        self._queue.append(job)
        self._jobs[job_id] = job
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        """Return the result of a completed job, or None if not yet available."""
        if job_id not in self._jobs:
            raise KeyError(f"Job '{job_id}' not found.")
        return self._results.get(job_id)

    def process_next(self) -> str | None:
        """Process the next job in FIFO order. Returns the job_id processed."""
        if not self._queue:
            return None

        job = self._queue.popleft()
        job.status = "processing"

        try:
            if self._processor:
                result = self._processor(job.data)
            else:
                # Default processing: echo back the data with metadata
                result = {"status": "completed", "data": job.data}
            job.result = result
            job.status = "completed"
            self._results[job.job_id] = result
        except Exception as e:
            job.status = "failed"
            self._results[job.job_id] = {"status": "failed", "error": str(e)}

        return job.job_id

    def process_all(self) -> list[str]:
        """Process all jobs currently in the queue. Returns list of processed job_ids."""
        processed = []
        while self._queue:
            job_id = self.process_next()
            if job_id:
                processed.append(job_id)
        return processed

    def get_job_status(self, job_id: str) -> str | None:
        """Return the status of a job."""
        if job_id not in self._jobs:
            raise KeyError(f"Job '{job_id}' not found.")
        return self._jobs[job_id].status

    @property
    def pending_count(self) -> int:
        """Number of jobs waiting in the queue."""
        return len(self._queue)

    @property
    def total_jobs(self) -> int:
        """Total number of jobs ever added."""
        return len(self._jobs)

    def __len__(self) -> int:
        return self.pending_count

    def __repr__(self) -> str:
        return (
            f"JobQueue(pending={self.pending_count}, "
            f"total={self.total_jobs})"
        )


# --- Example usage ---
if __name__ == "__main__":
    queue = JobQueue()

    job_id1 = queue.add_job("job1", {"task": "process_data"})
    job_id2 = queue.add_job("job2", {"task": "send_email"})
    job_id3 = queue.add_job("job3", {"task": "generate_report"})

    print(f"Queue: {queue}")
    print(f"Status of job1: {queue.get_job_status('job1')}")
    print(f"Result of job1 before processing: {queue.get_result('job1')}")

    # Process all jobs
    processed = queue.process_all()
    print(f"Processed jobs: {processed}")

    print(f"Result of job1: {queue.get_result('job1')}")
    print(f"Result of job2: {queue.get_result('job2')}")
    print(f"Status of job3: {queue.get_job_status('job3')}")