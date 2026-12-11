from typing import Callable, Any


class JobQueue:
    def __init__(self):
        self._jobs: dict[str, dict] = {}
        self._retry_counts: dict[str, int] = {}
        self._backoff_delays: dict[str, list[float]] = {}

    def add_job(self, job_id: str, data: dict) -> None:
        """Add a job to the queue."""
        self._jobs[job_id] = data
        if job_id not in self._retry_counts:
            self._retry_counts[job_id] = 0
        if job_id not in self._backoff_delays:
            self._backoff_delays[job_id] = []

    def process_job(self, job_id: str, processor: Callable) -> bool:
        """
        Process a job with retry logic.

        Makes up to 4 total attempts (initial + 3 retries).
        On failure, records exponential backoff delays (1s, 2s, 4s) without actually sleeping.

        Returns True if the first attempt succeeds, False if all 4 attempts raise.
        """
        if job_id not in self._jobs:
            raise ValueError(f"Job {job_id} not found")

        data = self._jobs[job_id]
        max_attempts = 4
        base_delay = 1.0

        for attempt in range(max_attempts):
            try:
                processor(data)
                # Success on this attempt
                return True
            except Exception:
                # Failure: record retry count and backoff delay
                if attempt < max_attempts - 1:
                    # Record the backoff delay for this retry
                    delay = base_delay * (2 ** attempt)
                    self._backoff_delays[job_id].append(delay)
                    self._retry_counts[job_id] = attempt + 1

        # All attempts failed
        return False