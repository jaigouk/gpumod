import time
from typing import Any, Callable, Dict, List, Optional


class JobQueue:
    """A minimal in-memory job queue with retry/backoff bookkeeping.

    Retries are recorded as data (no sleeping): the exponential backoff
    delays for a job are 1.0s, 2.0s, 4.0s between its 4 attempts.
    """

    MAX_ATTEMPTS = 4  # 1 initial attempt + 3 retries
    BASE_DELAY = 1.0
    SLEEP = time.sleep  # kept for API parity; never invoked by process_job

    def __init__(self) -> None:
        self._jobs: Dict[str, dict] = {}
        self._attempts: Dict[str, int] = {}
        self._delays: Dict[str, List[float]] = {}
        self._succeeded: Dict[str, bool] = {}

    # ------------------------------------------------------------------ jobs

    def add_job(self, job_id: str, data: dict) -> None:
        self._jobs[job_id] = dict(data)
        self._attempts[job_id] = 0
        self._delays[job_id] = []
        self._succeeded[job_id] = False

    def get_data(self, job_id: str) -> dict:
        return self._jobs[job_id]

    # --------------------------------------------------------------- retries

    @staticmethod
    def retry_delay(attempt: int, base: float = BASE_DELAY) -> Optional[float]:
        """Delay to wait *after* `attempt` (1-based) before retrying.

        attempt 1 -> 1.0s, attempt 2 -> 2.0s, attempt 3 -> 4.0s.
        Returns None when no further retry is allowed.
        """
        if attempt >= JobQueue.MAX_ATTEMPTS:
            return None
        return base * (2 ** (attempt - 1))

    def retry_count(self, job_id: str) -> int:
        """Number of retries performed for a job (attempts - 1, >= 0)."""
        return max(0, self._attempts.get(job_id, 0) - 1)

    def attempt_count(self, job_id: str) -> int:
        return self._attempts.get(job_id, 0)

    def recorded_delays(self, job_id: str) -> List[float]:
        return list(self._delays.get(job_id, []))

    # --------------------------------------------------------------- process

    def process_job(self, job_id: str, processor: Callable[[dict], Any]) -> bool:
        """Run `processor(data)` for `job_id`, retrying on any exception.

        Returns True on the first successful attempt, False if all
        MAX_ATTEMPTS attempts raise. Delays are recorded, never slept.
        """
        if job_id not in self._jobs:
            raise KeyError(f"unknown job_id: {job_id!r}")

        data = self._jobs[job_id]
        self._attempts[job_id] = 0
        self._delays[job_id] = []

        for attempt in range(1, self.MAX_ATTEMPTS + 1):
            self._attempts[job_id] = attempt
            try:
                processor(data)
            except Exception:
                delay = self.retry_delay(attempt)
                if delay is None:      # no retries left
                    break
                self._delays[job_id].append(delay)
            else:
                self._succeeded[job_id] = True
                return True

        self._succeeded[job_id] = False
        return False