from typing import Callable


class JobQueue:
    def __init__(self):
        self._jobs: dict[str, dict] = {}
        self._retry_counts: dict[str, int] = {}
        self._recorded_delays: dict[str, list[float]] = {}

    def add_job(self, job_id: str, data: dict) -> None:
        """Store a job with its associated data."""
        self._jobs[job_id] = data
        self._retry_counts[job_id] = 0
        self._recorded_delays[job_id] = []

    def get_retry_count(self, job_id: str) -> int:
        """Return the number of retries performed for a given job."""
        return self._retry_counts.get(job_id, 0)

    def get_recorded_delays(self, job_id: str) -> list[float]:
        """Return the list of backoff delays that would have been applied."""
        return self._recorded_delays.get(job_id, [])

    def process_job(self, job_id: str, processor: Callable) -> bool:
        """
        Process a job using the given processor callable.

        Calls processor(data) where data is the dict passed to add_job().
        On exception, retries up to 3 times (4 total attempts) with
        exponential backoff delays of 1s, 2s, 4s recorded as data
        rather than actually sleeping.

        Returns True on first success, False if all 4 attempts fail.
        """
        if job_id not in self._jobs:
            raise KeyError(f"Job '{job_id}' not found in queue.")

        data = self._jobs[job_id]
        max_attempts = 4
        base_delay = 1.0
        self._retry_counts[job_id] = 0
        self._recorded_delays[job_id] = []

        for attempt in range(max_attempts):
            try:
                processor(data)
                return True
            except Exception:
                if attempt < max_attempts - 1:
                    delay = base_delay * (2 ** attempt)
                    self._recorded_delays[job_id].append(delay)
                    self._retry_counts[job_id] += 1

        return False