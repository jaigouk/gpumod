import time
from typing import Callable, Dict, Any


class JobQueue:
    def __init__(self):
        self.jobs: Dict[str, Dict[str, Any]] = {}
        self.retry_counts: Dict[str, int] = {}
        self.recorded_delays: Dict[str, list] = {}

    def add_job(self, job_id: str, data: dict) -> None:
        """Add a job to the queue with its data."""
        self.jobs[job_id] = data
        self.retry_counts[job_id] = 0
        self.recorded_delays[job_id] = []

    def process_job(self, job_id: str, processor: Callable) -> bool:
        """
        Process a job with retry logic.

        Args:
            job_id: The ID of the job to process.
            processor: A callable that takes the job's data dict and processes it.

        Returns:
            True if the job was processed successfully on any attempt, False otherwise.
        """
        if job_id not in self.jobs:
            raise ValueError(f"Job '{job_id}' not found in queue")

        data = self.jobs[job_id]
        max_attempts = 4
        backoff_delays = [1, 2, 4]  # delays for retries (after 1st, 2nd, 3rd failure)

        for attempt in range(max_attempts):
            try:
                processor(data)
                return True
            except Exception:
                if attempt < max_attempts - 1:
                    # Record the backoff delay (do not actually sleep)
                    self.recorded_delays[job_id].append(backoff_delays[attempt])
                    self.retry_counts[job_id] = attempt + 1
                    # In a real implementation, you would sleep here:
                    # time.sleep(backoff_delays[attempt])
                else:
                    # All attempts exhausted
                    self.retry_counts[job_id] = max_attempts - 1

        return False