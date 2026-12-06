import time
from typing import Any, Callable, Dict, List, Optional


class JobQueue:
    """Job queue with bounded exponential-backoff retry support."""

    MAX_ATTEMPTS = 4
    BASE_DELAY = 1.0

    def __init__(self, sleep: Callable[[float], None] = time.sleep) -> None:
        self._jobs: Dict[str, Any] = {}
        self._attempts: Dict[str, int] = {}
        self._retry_delays: Dict[str, List[float]] = {}
        self._last_error: Dict[str, Optional[BaseException]] = {}
        self._sleep = sleep

    # -- queue management -------------------------------------------------

    def add_job(self, job_id: str, data: Any) -> None:
        self._jobs[job_id] = data
        self._attempts[job_id] = 0
        self._retry_delays[job_id] = []
        self._last_error[job_id] = None

    def remove_job(self, job_id: str) -> None:
        self._jobs.pop(job_id, None)
        self._attempts.pop(job_id, None)
        self._retry_delays.pop(job_id, None)
        self._last_error.pop(job_id, None)

    # -- retry / processing ----------------------------------------------

    def process_job(self, job_id: str, processor: Callable[[Any], Any]) -> bool:
        """Run `processor(data)` for `job_id`, retrying up to MAX_ATTEMPTS-1 times."""
        if job_id not in self._jobs:
            raise KeyError(f"unknown job id: {job_id!r}")

        data = self._jobs[job_id]
        self._attempts[job_id] = 0
        self._retry_delays[job_id] = []
        self._last_error[job_id] = None

        for attempt in range(1, self.MAX_ATTEMPTS + 1):
            self._attempts[job_id] = attempt
            try:
                processor(data)
            except Exception as exc:  # noqa: BLE001 - any failure triggers a retry
                self._last_error[job_id] = exc
                if attempt >= self.MAX_ATTEMPTS:
                    return False
                delay = self.backoff_delay(attempt)
                self._retry_delays[job_id].append(delay)
                self._sleep(delay)
            else:
                return True

        return False

    # -- backoff (recorded, never slept for real in tests) ---------------

    def backoff_delay(self, attempt: int) -> float:
        """Delay before the retry that follows the given attempt: 1, 2, 4, ..."""
        return self.BASE_DELAY * (2 ** (attempt - 1))

    # -- introspection ----------------------------------------------------

    def attempts(self, job_id: str) -> int:
        return self._attempts.get(job_id, 0)

    def retry_count(self, job_id: str) -> int:
        return len(self._retry_delays.get(job_id, ()))

    def retry_delays(self, job_id: str) -> List[float]:
        return list(self._retry_delays.get(job_id, ()))

    def last_error(self, job_id: str) -> Optional[BaseException]:
        return self._last_error.get(job_id)

    def reset_job(self, job_id: str) -> None:
        self._attempts[job_id] = 0
        self._retry_delays[job_id] = []
        self._last_error[job_id] = None