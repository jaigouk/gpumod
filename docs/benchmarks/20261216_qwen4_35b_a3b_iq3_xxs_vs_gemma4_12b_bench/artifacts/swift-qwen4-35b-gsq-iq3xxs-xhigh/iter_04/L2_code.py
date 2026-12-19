import time
from typing import Any, Callable, Dict, List, Optional


class JobQueue:
    """In-memory job queue with bounded retry and recorded exponential backoff."""

    MAX_ATTEMPTS = 4          # initial attempt + 3 retries
    BASE_DELAY = 1.0          # seconds; delays are 1, 2, 4

    def __init__(self, sleeper: Optional[Callable[[float], Any]] = None):
        self._jobs: Dict[str, dict] = {}
        self._attempts: Dict[str, int] = {}
        self._delays: Dict[str, List[float]] = {}
        self._sleeper = sleeper if sleeper is not None else self._record_delay

    # --- queue basics -------------------------------------------------
    def add_job(self, job_id: str, data: dict) -> str:
        self._jobs[job_id] = data
        self._attempts.setdefault(job_id, 0)
        self._delays.setdefault(job_id, [])
        return job_id

    def get(self, job_id: str) -> dict:
        return self._jobs[job_id]

    # --- retry --------------------------------------------------------
    def process_job(self, job_id: str, processor: Callable[[dict], Any]) -> bool:
        if job_id not in self._jobs:
            raise KeyError(f"unknown job_id: {job_id!r}")

        data = self._jobs[job_id]
        self._attempts[job_id] = 0
        self._delays[job_id] = []

        for attempt in range(1, self.MAX_ATTEMPTS + 1):
            try:
                processor(data)
            except Exception:
                if attempt == self.MAX_ATTEMPTS:
                    self._attempts[job_id] = attempt
                    return False
                delay = self.BASE_DELAY * (2 ** (attempt - 1))
                self._attempts[job_id] = attempt
                self._delays[job_id].append(delay)
                self._sleeper(delay)
            else:
                return True

        return False  # unreachable, kept for clarity

    # --- observability ------------------------------------------------
    def retry_count(self, job_id: str) -> int:
        """Number of attempts made (1 == succeeded first try)."""
        return self._attempts.get(job_id, 0)

    def backoff_delays(self, job_id: str) -> List[float]:
        return list(self._delays.get(job_id, []))

    # --- default sleeper: records instead of sleeping -----------------
    @staticmethod
    def _record_delay(delay: float) -> None:
        return None


def real_sleep(seconds: float) -> None:
    time.sleep(seconds)