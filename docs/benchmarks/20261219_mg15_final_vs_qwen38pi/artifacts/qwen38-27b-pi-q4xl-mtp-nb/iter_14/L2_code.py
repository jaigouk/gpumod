from typing import Callable, Any


class JobQueue:
    def __init__(self):
        self._jobs: dict[str, dict] = {}
        self._retry_counts: dict[str, int] = {}
        self._backoff_delays: list[float] = [1.0, 2.0, 4.0]

    def add_job(self, job_id: str, data: dict) -> None:
        """Add a job to the queue."""
        self._jobs[job_id] = data
        if job_id not in self._retry_counts:
            self._retry_counts[job_id] = 0

    def get_job(self, job_id: str) -> dict | None:
        """Get a job's data by ID."""
        return self._jobs.get(job_id)

    def process_job(self, job_id: str, processor: Callable) -> bool:
        """
        Process a job with retry logic.

        Args:
            job_id: The ID of the job to process.
            processor: A callable that processes the job data.

        Returns:
            True if the job was processed successfully on any attempt,
            False if all 4 attempts raised exceptions.
        """
        if job_id not in self._jobs:
            raise ValueError(f"Job with ID '{job_id}' not found")

        data = self._jobs[job_id]
        max_attempts = 4  # initial + 3 retries

        for attempt in range(max_attempts):
            try:
                processor(data)
                return True
            except Exception:
                if attempt < max_attempts - 1:
                    # Record the backoff delay (do not actually sleep)
                    delay = self._backoff_delays[attempt]
                    self._retry_counts[job_id] = attempt + 1
                    # Store the delay as data (e.g., in a separate structure or attribute)
                    if not hasattr(self, '_recorded_delays'):
                        self._recorded_delays: dict[str, list[float]] = {}
                    if job_id not in self._recorded_delays:
                        self._recorded_delays[job_id] = []
                    self._recorded_delays[job_id].append(delay)

        # All attempts failed
        return False