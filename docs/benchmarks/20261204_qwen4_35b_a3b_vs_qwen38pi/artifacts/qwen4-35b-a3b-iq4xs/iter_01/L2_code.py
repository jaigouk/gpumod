import time
from typing import Any, Callable, Dict, List, Optional


class JobQueue:
    """Job queue with retry-once-per-failure processing."""

    MAX_ATTEMPTS = 4  # initial attempt + 3 retries
    BACKOFF_BASE = 1  # seconds -> delays of 1s, 2s, 4s

    def __init__(self, sleep: Callable[[float], None] = None) -> None:
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._retry_counts: Dict[str, int] = {}
        self._retry_delays: Dict[str, List[float]] = {}
        self._last_errors: Dict[str, Optional[str]] = {}
        self._succeeded: Dict[str, bool] = {}
        # Injectable so tests can observe timing; defaults to a no-op because
        # backoff delays are recorded as data rather than slept on.
        self._sleep = sleep if sleep is not None else (lambda _seconds: None)

    # ------------------------------------------------------------------
    # Queue API
    # ------------------------------------------------------------------
    def add_job(self, job_id: str, data: Dict[str, Any]) -> None:
        self._jobs[job_id] = data
        self._retry_counts[job_id] = 0
        self._retry_delays[job_id] = []
        self._last_errors[job_id] = None
        self._succeeded[job_id] = False

    def get_job(self, job_id: str) -> Dict[str, Any]:
        return self._jobs[job_id]

    def __contains__(self, job_id: str) -> bool:
        return job_id in self._jobs

    def __len__(self) -> int:
        return len(self._jobs)

    # ------------------------------------------------------------------
    # Retry bookkeeping
    # ------------------------------------------------------------------
    def backoff_for(self, failed_attempt: int) -> float:
        """Delay in seconds after `failed_attempt` (1-based) failures."""
        return float(self.BACKOFF_BASE * (2 ** (failed_attempt - 1)))

    def retry_count(self, job_id: str) -> int:
        return self._retry_counts.get(job_id, 0)

    def retry_delays(self, job_id: str) -> List[float]:
        return list(self._retry_delays.get(job_id, []))

    def last_error(self, job_id: str) -> Optional[str]:
        return self._last_errors.get(job_id)

    def succeeded(self, job_id: str) -> bool:
        return self._succeeded.get(job_id, False)

    # ------------------------------------------------------------------
    # Processing
    # ------------------------------------------------------------------
    def process_job(
        self, job_id: str, processor: Callable[[Dict[str, Any]], Any]
    ) -> bool:
        if job_id not in self._jobs:
            raise KeyError(f"Unknown job_id: {job_id!r}")

        data = self._jobs[job_id]
        delays: List[float] = []

        for attempt in range(1, self.MAX_ATTEMPTS + 1):
            try:
                processor(data)
            except Exception as exc:
                self._last_errors[job_id] = f"{type(exc).__name__}: {exc}"
                if attempt >= self.MAX_ATTEMPTS:
                    self._retry_counts[job_id] = len(delays)
                    self._retry_delays[job_id] = delays
                    self._succeeded[job_id] = False
                    return False
                delays.append(self.backoff_for(attempt))  # recorded, never slept
                self._retry_counts[job_id] = len(delays)
                self._retry_delays[job_id] = list(delays)
                self._sleep(delays[-1])  # no-op by default
            else:
                self._retry_counts[job_id] = len(delays)
                self._retry_delays[job_id] = list(delays)
                self._last_errors[job_id] = None
                self._succeeded[job_id] = True
                return True

        return False  # unreachable