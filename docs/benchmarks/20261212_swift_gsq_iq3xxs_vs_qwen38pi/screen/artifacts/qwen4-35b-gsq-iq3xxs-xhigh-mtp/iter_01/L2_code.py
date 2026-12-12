from typing import Any, Callable, Dict, List, Optional

DEFAULT_MAX_ATTEMPTS = 4
DEFAULT_BASE_BACKOFF = 1.0


class JobQueue:
    """
    A minimal in-memory job queue with retry support.

    Retry policy: up to 4 total attempts (1 initial + 3 retries) with
    exponential backoff delays of 1s, 2s, 4s. Delays are recorded as data
    rather than actually slept.
    """

    def __init__(
        self,
        max_attempts: int = DEFAULT_MAX_ATTEMPTS,
        base_backoff: float = DEFAULT_BASE_BACKOFF,
    ) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._attempts: Dict[str, int] = {}
        self._delays: Dict[str, List[float]] = {}
        self._results: Dict[str, bool] = {}
        self._max_attempts = max_attempts
        self._base_backoff = base_backoff

    # ------------------------------------------------------------------
    # Queue management
    # ------------------------------------------------------------------
    def add_job(self, job_id: str, data: Dict[str, Any]) -> None:
        self._jobs[job_id] = data
        self._attempts[job_id] = 0
        self._delays[job_id] = []
        self._results.pop(job_id, None)

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        return self._jobs.get(job_id)

    def remove_job(self, job_id: str) -> None:
        self._jobs.pop(job_id, None)
        self._attempts.pop(job_id, None)
        self._delays.pop(job_id, None)
        self._results.pop(job_id, None)

    def job_ids(self) -> List[str]:
        return list(self._jobs)

    # ------------------------------------------------------------------
    # Retry bookkeeping
    # ------------------------------------------------------------------
    def retry_count(self, job_id: str) -> int:
        """Total attempts made for job_id (0 if never processed)."""
        return self._attempts.get(job_id, 0)

    def backoff_delays(self, job_id: str) -> List[float]:
        """Recorded backoff delays (seconds) for job_id."""
        return list(self._delays.get(job_id, []))

    def result(self, job_id: str) -> Optional[bool]:
        return self._results.get(job_id)

    def compute_backoff(self, attempt_index: int) -> float:
        """Delay after a failed attempt (0-based): 1.0, 2.0, 4.0, ..."""
        return self._base_backoff * (2 ** attempt_index)

    # ------------------------------------------------------------------
    # Processing
    # ------------------------------------------------------------------
    def process_job(self, job_id: str, processor: Callable) -> bool:
        """
        Run `processor(data)` for the job identified by `job_id`.

        Retries on any exception, up to `max_attempts` total attempts,
        recording exponential backoff delays instead of sleeping.

        Returns True if any attempt succeeded, False otherwise.
        """
        if job_id not in self._jobs:
            raise KeyError(f"unknown job_id: {job_id!r}")

        data = self._jobs[job_id]
        delays: List[float] = []
        success = False

        for attempt in range(1, self._max_attempts + 1):
            try:
                processor(data)
            except Exception:
                self._attempts[job_id] = attempt
                if attempt < self._max_attempts:
                    delays.append(self.compute_backoff(attempt - 1))
            else:
                self._attempts[job_id] = attempt
                success = True
                break

        self._delays[job_id] = delays
        self._results[job_id] = success
        return success