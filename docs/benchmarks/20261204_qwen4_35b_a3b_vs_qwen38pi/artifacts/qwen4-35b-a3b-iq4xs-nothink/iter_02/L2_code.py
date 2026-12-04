from typing import Any, Callable, Dict, List


class JobQueue:
    def __init__(self) -> None:
        self._jobs: Dict[str, dict] = {}
        self._retry_counts: Dict[str, int] = {}
        self._recorded_delays: Dict[str, List[float]] = {}

    def add_job(self, job_id: str, data: dict) -> None:
        """Store a job with its associated data."""
        self._jobs[job_id] = data
        self._retry_counts[job_id] = 0
        self._recorded_delays[job_id] = []

    def get_retry_count(self, job_id: str) -> int:
        """Return the number of retries recorded for a job."""
        return self._retry_counts.get(job_id, 0)

    def get_recorded_delays(self, job_id: str) -> List[float]:
        """Return the list of backoff delays that were scheduled for a job."""
        return list(self._recorded_delays.get(job_id, []))

    def process_job(self, job_id: str, processor: Callable) -> bool:
        """
        Attempt to process a job by calling processor(data).

        Retries up to 3 times (4 total attempts) on exception,
        using exponential backoff delays of 1s, 2s, 4s.
        Delays are recorded rather than actually slept.

        Returns True if the processor succeeds, False if all attempts fail.
        """
        data = self._jobs[job_id]
        max_attempts = 4
        backoff_base = 1  # seconds

        for attempt in range(max_attempts):
            try:
                processor(data)
                return True
            except Exception:
                if attempt < max_attempts - 1:
                    delay = backoff_base * (2 ** attempt)
                    self._recorded_delays[job_id].append(delay)
                    self._retry_counts[job_id] += 1

        return False