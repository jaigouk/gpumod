import time
import logging
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger(__name__)

MAX_ATTEMPTS = 4
BACKOFF_DELAYS = (1.0, 2.0, 4.0)


class JobQueue:
    """Minimal job queue with retry/exponential-backoff support."""

    def __init__(self, sleeper: Callable[[float], Any] = time.sleep) -> None:
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._attempts: Dict[str, int] = {}
        self._retry_counts: Dict[str, int] = {}
        self._delays: Dict[str, List[float]] = {}
        self._last_error: Dict[str, Optional[BaseException]] = {}
        self._sleeper = sleeper

    # -- registration ----------------------------------------------------
    def add_job(self, job_id: str, data: Dict[str, Any]) -> None:
        if job_id in self._jobs:
            raise KeyError(f"job already exists: {job_id!r}")
        self._jobs[job_id] = data
        self._attempts[job_id] = 0
        self._retry_counts[job_id] = 0
        self._delays[job_id] = []
        self._last_error[job_id] = None

    def get_data(self, job_id: str) -> Dict[str, Any]:
        return self._jobs[job_id]

    # -- introspection ---------------------------------------------------
    def attempts(self, job_id: str) -> int:
        return self._attempts.get(job_id, 0)

    def retry_count(self, job_id: str) -> int:
        """Number of retries actually performed (attempts - 1, floored at 0)."""
        return self._retry_counts.get(job_id, 0)

    def recorded_delays(self, job_id: str) -> List[float]:
        return list(self._delays.get(job_id, ()))

    def last_error(self, job_id: str) -> Optional[BaseException]:
        return self._last_error.get(job_id)

    # -- processing ------------------------------------------------------
    def _backoff(self, job_id: str, retry_index: int) -> float:
        delay = BACKOFF_DELAYS[retry_index]
        self._delays[job_id].append(delay)
        self._retry_counts[job_id] += 1
        logger.warning(
            "job %s failed; retry %d/%d after %.1fs",
            job_id, retry_index + 1, MAX_ATTEMPTS - 1, delay,
        )
        self._sleeper(delay)
        return delay

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self._jobs:
            raise KeyError(f"unknown job: {job_id!r}")

        data = self._jobs[job_id]
        self._attempts[job_id] = 0
        self._retry_counts[job_id] = 0
        self._delays[job_id] = []
        self._last_error[job_id] = None

        for attempt in range(MAX_ATTEMPTS):
            self._attempts[job_id] = attempt + 1
            try:
                processor(data)
            except Exception as exc:  # noqa: BLE001 - any processor failure retries
                self._last_error[job_id] = exc
                logger.exception("job %s attempt %d raised", job_id, attempt + 1)
                if attempt < MAX_ATTEMPTS - 1:
                    self._backoff(job_id, attempt)
                    continue
                return False
            return True

        return False