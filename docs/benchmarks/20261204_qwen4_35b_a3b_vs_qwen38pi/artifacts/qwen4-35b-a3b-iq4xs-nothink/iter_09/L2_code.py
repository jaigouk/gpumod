from typing import Any, Callable, Dict, List


class JobQueue:
    def __init__(self) -> None:
        self._jobs: Dict[str, dict] = {}
        self._retry_counts: Dict[str, int] = {}
        self._recorded_delays: Dict[str, List[float]] = {}

    def add_job(self, job_id: str, data: dict) -> None:
        """Store a job's data for later processing."""
        self._jobs[job_id] = data
        self._retry_counts[job_id] = 0
        self._recorded_delays[job_id] = []

    def get_retry_count(self, job_id: str) -> int:
        """Return the number of retries recorded for a given job."""
        return self._retry_counts.get(job_id, 0)

    def get_recorded_delays(self, job_id: str) -> List[float]:
        """Return the list of backoff delays that were recorded for a job."""
        return list(self._recorded_delays.get(job_id, []))

    def process_job(self, job_id: str, processor: Callable[[dict], Any]) -> bool:
        """
        Attempt to process a job by calling `processor(data)`.

        Retries up to 3 times (4 total attempts) with exponential backoff.
        Backoff delays (1s, 2s, 4s) are recorded rather than actually slept.

        Returns True on first success, False if all attempts fail.
        """
        data = self._jobs[job_id]
        max_attempts = 4
        base_delay = 1  # seconds

        for attempt in range(max_attempts):
            try:
                processor(data)
                return True
            except Exception:
                # Record the retry count after a failure
                self._retry_counts[job_id] = attempt + 1

                # Calculate exponential backoff delay for next attempt
                if attempt < max_attempts - 1:
                    delay = base_delay * (2 ** attempt)
                    self._recorded_delays[job_id].append(delay)

        return False