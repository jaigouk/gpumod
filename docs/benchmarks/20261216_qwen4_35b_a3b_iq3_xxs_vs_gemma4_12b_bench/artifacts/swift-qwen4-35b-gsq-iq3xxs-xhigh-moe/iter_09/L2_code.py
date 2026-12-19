from typing import Any, Callable, Dict, List


class JobQueue:
    """In-memory job queue with retry / exponential backoff recording."""

    MAX_ATTEMPTS = 4          # initial attempt + 3 retries
    BASE_DELAY = 1.0          # seconds (recorded, never slept)

    def __init__(self) -> None:
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._retry_counts: Dict[str, int] = {}
        self._backoff_delays: Dict[str, List[float]] = {}

    def add_job(self, job_id: str, data: Dict[str, Any]) -> None:
        self._jobs[job_id] = data
        self._retry_counts[job_id] = 0
        self._backoff_delays[job_id] = []

    def process_job(self, job_id: str, processor: Callable[[Dict[str, Any]], Any]) -> bool:
        """Run `processor(data)` with up to 4 total attempts.

        Delays (1s, 2s, 4s) are recorded as data, not slept.
        Returns True on first success, False if all attempts raise.
        """
        data = self._jobs[job_id]
        self._retry_counts[job_id] = 0
        self._backoff_delays[job_id] = []

        for attempt in range(1, self.MAX_ATTEMPTS + 1):
            try:
                processor(data)
                return True
            except Exception:
                if attempt == self.MAX_ATTEMPTS:
                    return False
                delay = self.BASE_DELAY * (2 ** (attempt - 1))
                self._retry_counts[job_id] = attempt
                self._backoff_delays[job_id].append(delay)

        return False

    def retry_count(self, job_id: str) -> int:
        return self._retry_counts.get(job_id, 0)

    def backoff_delays(self, job_id: str) -> List[float]:
        return list(self._backoff_delays.get(job_id, []))