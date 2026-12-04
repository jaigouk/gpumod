from typing import Callable, Any


class JobQueue:
    def __init__(self):
        self._jobs: dict[str, dict] = {}
        self._retry_counts: dict[str, int] = {}
        self._recorded_delays: dict[str, list[float]] = {}

    def add_job(self, job_id: str, data: dict) -> None:
        """Store a job with its associated data."""
        self._jobs[job_id] = data

    def get_retry_count(self, job_id: str) -> int:
        """Return the number of retries that were attempted for a job."""
        return self._retry_counts.get(job_id, 0)

    def get_recorded_delays(self, job_id: str) -> list[float]:
        """Return the list of backoff delays recorded for a job."""
        return self._recorded_delays.get(job_id, [])

    def process_job(self, job_id: str, processor: Callable[[dict], Any]) -> bool:
        """
        Process a job using the given processor function.

        Retries up to 3 times (4 total attempts) with exponential backoff.
        Backoff delays are recorded rather than actually slept.

        Returns True on first successful attempt, False if all attempts fail.
        """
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