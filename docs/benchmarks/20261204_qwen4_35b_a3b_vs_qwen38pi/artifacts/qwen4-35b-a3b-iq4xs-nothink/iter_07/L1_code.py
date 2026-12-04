from collections import deque


class Job:
    """Represents a single job in the queue."""

    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"

    def __init__(self, job_id: str, data: dict):
        self.job_id = job_id
        self.data = data
        self.status = Job.PENDING
        self.result = None
        self.error = None

    def __repr__(self):
        return f"Job(job_id={self.job_id!r}, status={self.status!r})"


class JobQueue:
    """A basic FIFO job queue."""

    def __init__(self, processor=None):
        """
        Initialize the job queue.

        Args:
            processor: Optional callable that takes a dict and returns a dict.
                       If None, uses a default pass-through processor.
        """
        self._jobs = {}          # job_id -> Job object
        self._queue = deque()    # FIFO queue of job_ids
        self._processor = processor or self._default_processor

    @staticmethod
    def _default_processor(data: dict) -> dict:
        """Default processor that returns the input data as result."""
        return {"status": "completed", "data": data}

    def add_job(self, job_id: str, data: dict) -> str:
        """
        Add a job to the queue.

        Args:
            job_id: Unique identifier for the job.
            data: Dictionary containing job data.

        Returns:
            The job_id of the added job.

        Raises:
            ValueError: If job_id already exists.
        """
        if job_id in self._jobs:
            raise ValueError(f"Job with id '{job_id}' already exists.")

        job = Job(job_id, data)
        self._jobs[job_id] = job
        self._queue.append(job_id)
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        """
        Get the result of a completed job.

        Args:
            job_id: The job identifier.

        Returns:
            The result dict if the job is completed, None otherwise.

        Raises:
            KeyError: If job_id does not exist.
        """
        if job_id not in self._jobs:
            raise KeyError(f"Job '{job_id}' not found.")

        job = self._jobs[job_id]
        if job.status == Job.COMPLETED:
            return job.result
        return None

    def process_next(self) -> str | None:
        """
        Process the next job in the queue.

        Returns:
            The job_id that was processed, or None if queue is empty.
        """
        if not self._queue:
            return None

        job_id = self._queue.popleft()
        job = self._jobs[job_id]
        job.status = Job.PROCESSING

        try:
            job.result = self._processor(job.data)
            job.status = Job.COMPLETED
        except Exception as e:
            job.error = str(e)
            job.status = Job.FAILED

        return job_id

    def process_all(self) -> list[str]:
        """
        Process all jobs currently in the queue.

        Returns:
            List of job_ids that were processed.
        """
        processed = []
        while self._queue:
            job_id = self.process_next()
            if job_id is not None:
                processed.append(job_id)
        return processed

    def get_status(self, job_id: str) -> str | None:
        """Get the current status of a job."""
        if job_id not in self._jobs:
            raise KeyError(f"Job '{job_id}' not found.")
        return self._jobs[job_id].status

    def pending_count(self) -> int:
        """Return the number of jobs waiting in the queue."""
        return len(self._queue)

    def __len__(self) -> int:
        """Return total number of jobs (pending + processed)."""
        return len(self._jobs)

    def __repr__(self):
        return (
            f"JobQueue(total={len(self._jobs)}, "
            f"pending={self.pending_count()})"
        )


# --- Example usage ---
if __name__ == "__main__":
    # Custom processor example
    def my_processor(data: dict) -> dict:
        if data.get("task") == "process_data":
            return {"status": "done", "output": [x * 2 for x in data.get("numbers", [])]}
        return {"status": "unknown task"}

    queue = JobQueue(processor=my_processor)

    # Add jobs
    job1 = queue.add_job("job1", {"task": "process_data", "numbers": [1, 2, 3]})
    job2 = queue.add_job("job2", {"task": "process_data", "numbers": [4, 5, 6]})

    print(f"Queue: {queue}")
    print(f"Pending: {queue.pending_count()}")

    # Process all jobs
    processed = queue.process_all()
    print(f"Processed: {processed}")

    # Get results
    result1 = queue.get_result("job1")
    result2 = queue.get_result("job2")
    print(f"Result 1: {result1}")
    print(f"Result 2: {result2}")

    # Check status
    print(f"Status job1: {queue.get_status('job1')}")
    print(f"Pending after processing: {queue.pending_count()}")