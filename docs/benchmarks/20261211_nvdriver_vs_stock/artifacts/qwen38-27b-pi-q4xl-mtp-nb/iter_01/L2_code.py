from typing import Any, Callable, Dict


class JobQueue:
    def __init__(self):
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._retry_counts: Dict[str, int] = {}
        self._backoff_delays: Dict[str, list] = {}

    def add_job(self, job_id: str, data: Dict[str, Any]) -> None:
        """Add a job to the queue."""
        self._jobs[job_id] = data
        self._retry_counts[job_id] = 0
        self._backoff_delays[job_id] = []

    def process_job(self, job_id: str, processor: Callable) -> bool:
        """Process a job with retry logic.

        Args:
            job_id: The ID of the job to process.
            processor: A callable that takes the job data dict and processes it.

        Returns:
            True if the job was processed successfully, False if all attempts failed.
        """
        if job_id not in self._jobs:
            raise KeyError(f"Job with id '{job_id}' not found")

        data = self._jobs[job_id]
        max_attempts = 4
        backoff_delays = [1, 2, 4]  # delays after attempt 1, 2, 3

        for attempt in range(max_attempts):
            try:
                processor(data)
                return True
            except Exception:
                if attempt < max_attempts - 1:
                    # Record the backoff delay (do not actually sleep)
                    self._backoff_delays[job_id].append(backoff_delays[attempt])
                    self._retry_counts[job_id] = attempt + 1
                else:
                    # All attempts exhausted
                    self._retry_counts[job_id] = max_attempts - 1

        return False