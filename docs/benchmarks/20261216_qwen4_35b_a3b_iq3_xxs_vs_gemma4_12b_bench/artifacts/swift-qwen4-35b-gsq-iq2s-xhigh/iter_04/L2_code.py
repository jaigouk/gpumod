from __future__ import annotations

from typing import Any, Callable, Dict, List

class JobQueue:
    """In-memory job queue with retry-on-exception processing.

    Delays are computed but never slept; they are recorded as data.
    """

    MAX_ATTEMPTS = 4          # initial attempt + 3 retries
    BASE_DELAY = 1.0          # exponential backoff base (seconds)

    def __init__(self) -> None:
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._retry_counts: Dict[str, int] = {}
        self._delays: Dict[str, List[float]] = {}
        self._attempts: Dict[str, int] = {}
        self._last_error: Dict[str, BaseException] = {}

    # ------------------------------------------------------------------ core
    def add_job(self, job_id: str, data: Dict[str, Any]) -> None:
        self._jobs[job_id] = data

    def get_job(self, job_id: str) -> Dict[str, Any]:
        return self._jobs[job_id]

    def process_job(
        self, job_id: str, processor: Callable[[Dict[str, Any]], Any]
    ) -> bool:
        if job_id not in self._jobs:
            raise KeyError(f"unknown job_id: {job_id!r}")

        data = self._jobs[job_id]

        for attempt in range(1, self.MAX_ATTEMPTS + 1):
            self._attempts[job_id] = attempt
            try:
                processor(data)
            except Exception as exc:
                self._last_error[job_id] = exc
                if attempt < self.MAX_ATTEMPTS:
                    self._retry_counts[job_id] = (
                        self._retry_counts.get(job_id, 0) + 1
                    )
                    self._delays.setdefault(job_id, []).append(self.backoff(attempt))
                    continue
                return False
            self._last_error.pop(job_id, None)
            return True

        return False

    # ------------------------------------------------------------- helpers
    def backoff(self, attempt: int) -> float:
        """Seconds to wait after `attempt` (1-indexed): 1, 2, 4, ..."""
        return self.BASE_DELAY * (2 ** (attempt - 1))

    # ------------------------------------------------------------ inspection
    @property
    def retry_count(self) -> Dict[str, int]:
        return dict(self._retry_counts)

    @property
    def delays(self) -> Dict[str, List[float]]:
        return {job_id: list(d) for job_id, d in self._delays.items()}

    @property
    def attempts(self) -> Dict[str, int]:
        return dict(self._attempts)

    @property
    def last_error(self) -> Dict[str, BaseException]:
        return dict(self._last_error)

    def reset_job(self, job_id: str) -> None:
        self._retry_counts.pop(job_id, None)
        self._delays.pop(job_id, None)
        self._attempts.pop(job_id, None)
        self._last_error.pop(job_id, None)