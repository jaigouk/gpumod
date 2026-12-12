import time
from typing import Any, Callable, Dict, List, Optional


class JobQueue:
    """Queue of jobs with retry support (exponential backoff, no sleeping)."""

    MAX_ATTEMPTS = 4          # 1 initial attempt + 3 retries
    BASE_DELAY = 1.0          # seconds: 1s, 2s, 4s

    def __init__(self) -> None:
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._attempts: Dict[str, int] = {}
        self._retry_counts: Dict[str, int] = {}
        self._delays: Dict[str, List[float]] = {}
        self._errors: Dict[str, Optional[BaseException]] = {}

    # ------------------------------------------------------------------
    # Enqueue
    # ------------------------------------------------------------------
    def add_job(self, job_id: str, data: Dict[str, Any]) -> None:
        if not isinstance(data, dict):
            raise TypeError("job data must be a dict")
        self._jobs[job_id] = data
        self._attempts[job_id] = 0
        self._retry_counts[job_id] = 0
        self._delays[job_id] = []
        self._errors[job_id] = None

    def get_job(self, job_id: str) -> Dict[str, Any]:
        return self._jobs[job_id]

    # ------------------------------------------------------------------
    # Processing
    # ------------------------------------------------------------------
    def process_job(self, job_id: str, processor: Callable[[Dict[str, Any]], Any]) -> bool:
        """Run `processor(data)`, retrying up to MAX_ATTEMPTS-1 times.

        Returns True on the first successful attempt, False if every
        attempt raised. Backoff delays are recorded, never slept on.
        """
        if job_id not in self._jobs:
            raise KeyError(f"unknown job_id: {job_id!r}")

        data = self._jobs[job_id]
        self._attempts[job_id] = 0
        self._retry_counts[job_id] = 0
        self._delays[job_id] = []
        self._errors[job_id] = None

        for attempt in range(1, self.MAX_ATTEMPTS + 1):
            self._attempts[job_id] = attempt
            try:
                processor(data)
                return True
            except Exception as exc:                      # noqa: BLE001
                self._errors[job_id] = exc
                if attempt == self.MAX_ATTEMPTS:
                    return False
                self._retry_counts[job_id] += 1
                self._delays[job_id].append(
                    self._backoff_delay(self._retry_counts[job_id])
                )

        return False

    def _backoff_delay(self, retry_number: int) -> float:
        """retry 1 -> 1.0s, retry 2 -> 2.0s, retry 3 -> 4.0s."""
        return self.BASE_DELAY * (2 ** (retry_number - 1))

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------
    def attempts(self, job_id: str) -> int:
        return self._attempts.get(job_id, 0)

    def retry_count(self, job_id: str) -> int:
        return self._retry_counts.get(job_id, 0)

    def recorded_delays(self, job_id: str) -> List[float]:
        return list(self._delays.get(job_id, []))

    def last_error(self, job_id: str) -> Optional[BaseException]:
        return self._errors.get(job_id)