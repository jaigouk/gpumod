from typing import Any, Callable, Dict, List


class JobQueue:
    def __init__(self) -> None:
        self._jobs: Dict[str, dict] = {}
        self._retry_counts: Dict[str, int] = {}
        self._recorded_delays: Dict[str, List[float]] = {}

    def add_job(self, job_id: str, data: dict) -> None:
        """Add a job with the given id and data payload."""
        self._jobs[job_id] = data
        self._retry_counts[job_id] = 0
        self._recorded_delays[job_id] = []

    def get_retry_count(self, job_id: str) -> int:
        """Return how many retries were recorded for a job."""
        return self._retry_counts.get(job_id, 0)

    def get_recorded_delays(self, job_id: str) -> List[float]:
        """Return the list of backoff delays that would have been applied."""
        return list(self._recorded_delays.get(job_id, []))

    def process_job(self, job_id: str, processor: Callable[[dict], Any]) -> bool:
        """
        Attempt to process a job using the given processor callable.

        Makes up to 4 total attempts (1 initial + 3 retries).
        On failure, records exponential backoff delays (1s, 2s, 4s)
        without actually sleeping. Returns True on first success,
        False if all attempts raise an exception.
        """
        data = self._jobs[job_id]
        max_attempts = 4
        backoff_delays = [1, 2, 4]

        for attempt in range(max_attempts):
            try:
                processor(data)
                return True
            except Exception:
                # Record retry count (number of retries so far, not counting the last failed attempt's upcoming delay)
                self._retry_counts[job_id] = attempt + 1

                # If there are more attempts left, record the backoff delay
                if attempt < max_attempts - 1:
                    delay = backoff_delays[attempt]
                    self._recorded_delays[job_id].append(delay)
                    # No actual sleep — delay is recorded only

        return False