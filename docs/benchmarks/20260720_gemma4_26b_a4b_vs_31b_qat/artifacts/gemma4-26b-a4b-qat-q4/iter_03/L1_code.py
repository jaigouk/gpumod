from collections import deque

class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._jobs = {}
        self._results = {}

    def add_job(self, job_id: str, data: dict) -> str:
        """Add a job to the queue and return the job_id."""
        self._jobs[job_id] = data
        self._queue.append(job_id)
        return job_id

    def process_next_job(self) -> None:
        """Processes the next job in the FIFO queue."""
        if not self._queue:
            return

        job_id = self._queue.popleft()
        data = self._jobs.pop(job_id, None)

        if data is not None:
            # Simulating job processing by returning the input data in a result wrapper
            self._results[job_id] = {"status": "completed", "result": data}

    def get_result(self, job_id: str) -> dict | None:
        """Get the result of a completed job, returns None if not completed."""
        return self._results.get(job_id)