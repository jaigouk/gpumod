from typing import Any, Callable, Dict, List, Optional


class JobQueue:
    """Minimal job queue with retry support."""

    MAX_ATTEMPTS = 4          # initial attempt + 3 retries
    BASE_DELAY = 1.0          # seconds

    def __init__(self) -> None:
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._retry_counts: Dict[str, int] = {}
        self._delays: Dict[str, List[float]] = {}
        self._results: Dict[str, bool] = {}

    # ------------------------------------------------------------------ jobs

    def add_job(self, job_id: str, data: Dict[str, Any]) -> None:
        self._jobs[job_id] = data
        self._retry_counts[job_id] = 0
        self._delays[job_id] = []
        self._results.pop(job_id, None)

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        return self._jobs.get(job_id)

    def job_ids(self) -> List[str]:
        return list(self._jobs)

    # -------------------------------------------------------------- telemetry

    def get_retry_count(self, job_id: str) -> int:
        """Number of retries performed for this job (0 if no retry happened)."""
        return self._retry_counts.get(job_id, 0)

    def get_backoff_delays(self, job_id: str) -> List[float]:
        """Delays that *would* have been slept: 1.0, 2.0, 4.0."""
        return list(self._delays.get(job_id, ()))

    def get_result(self, job_id: str) -> Optional[bool]:
        return self._results.get(job_id)

    # ----------------------------------------------------------------- retry

    def _delay_for(self, attempt: int) -> float:
        """Exponential backoff for attempt n (1 -> 1s, 2 -> 2s, 3 -> 4s)."""
        return self.BASE_DELAY * (2 ** (attempt - 1))

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self._jobs:
            raise KeyError(f"unknown job_id: {job_id!r}")

        data = self._jobs[job_id]
        self._retry_counts[job_id] = 0
        self._delays[job_id] = []
        self._results.pop(job_id, None)

        delays = self._delays[job_id]

        for attempt in range(1, self.MAX_ATTEMPTS + 1):
            try:
                processor(data)
            except Exception:
                if attempt == self.MAX_ATTEMPTS:
                    self._retry_counts[job_id] = self.MAX_ATTEMPTS - 1
                    self._results[job_id] = False
                    return False
                # Record the backoff instead of sleeping.
                delays.append(self._delay_for(attempt))
                self._retry_counts[job_id] = attempt
                self._sleep(self._delay_for(attempt))  # no-op
            else:
                self._retry_counts[job_id] = attempt - 1
                self._results[job_id] = True
                return True

        self._results[job_id] = False
        return False

    @staticmethod
    def _sleep(seconds: float) -> None:
        """Backoff is recorded as data, never actually performed."""
        return None