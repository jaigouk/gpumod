import time
from typing import Any, Callable, Dict, List, Optional

__all__ = ["JobQueue"]


class JobQueue:
    """Job queue with retry handling using exponential backoff (delays recorded, never slept)."""

    MAX_ATTEMPTS = 4              # initial attempt + 3 retries
    BACKOFF_SECONDS = (1, 2, 4)   # used when attempts 1, 2, 3 fail

    def __init__(self) -> None:
        self._jobs: Dict[str, Any] = {}
        self._attempts: Dict[str, int] = {}
        self._delays: Dict[str, List[float]] = {}
        self._failed: List[str] = []
        self._last_error: Dict[str, Optional[BaseException]] = {}

    # -- queue API ---------------------------------------------------------

    def add_job(self, job_id: str, data: Any) -> None:
        self._jobs[job_id] = data
        self._attempts[job_id] = 0
        self._delays[job_id] = []
        self._last_error[job_id] = None

    def get_job(self, job_id: str) -> Any:
        if job_id not in self._jobs:
            raise KeyError(f"unknown job: {job_id!r}")
        return self._jobs[job_id]

    # -- processing / retry -------------------------------------------------

    def retry(self, job_id: str, processor: Callable, attempts: Optional[int] = None) -> bool:
        """Run `processor(data)` with up to `attempts` tries, recording backoff delays."""
        data = self.get_job(job_id)
        limit = attempts if attempts is not None else self.MAX_ATTEMPTS

        self._attempts[job_id] = 0
        self._delays[job_id] = []
        self._last_error[job_id] = None

        for n in range(1, limit + 1):
            self._attempts[job_id] = n
            try:
                processor(data)
            except BaseException as exc:
                self._last_error[job_id] = exc
                if n < limit:
                    self._delays[job_id].append(self.BACKOFF_SECONDS[n - 1])
                    continue
                if job_id not in self._failed:
                    self._failed.append(job_id)
                return False
            return True

        return False

    def process_job(self, job_id: str, processor: Callable) -> bool:
        return self.retry(job_id, processor, self.MAX_ATTEMPTS)

    # -- inspection ---------------------------------------------------------

    def retry_count(self, job_id: str) -> int:
        return max(0, self._attempts.get(job_id, 0) - 1)

    def attempts(self, job_id: str) -> int:
        return self._attempts.get(job_id, 0)

    def delays(self, job_id: str) -> List[float]:
        return list(self._delays.get(job_id, []))

    def failed_jobs(self) -> List[str]:
        return list(self._failed)

    def last_error(self, job_id: str) -> Optional[BaseException]:
        return self._last_error.get(job_id)