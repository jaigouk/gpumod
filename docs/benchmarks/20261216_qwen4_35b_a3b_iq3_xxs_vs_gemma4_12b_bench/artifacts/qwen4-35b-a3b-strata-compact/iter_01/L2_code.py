import time
from typing import Any, Callable, Dict, List

class JobQueue:
    """A minimal in-memory job queue with bounded retry support."""

    MAX_ATTEMPTS = 4          # initial attempt + 3 retries
    BASE_DELAY = 1.0          # seconds; delays are 1, 2, 4
    SLEEP_ENABLED = False     # delays are recorded, never actually slept

    def __init__(self) -> None:
        self._jobs: Dict[str, dict] = {}
        self._status: Dict[str, str] = {}
        self._retry_count: Dict[str, int] = {}
        self._backoff_delays: Dict[str, List[float]] = {}
        self._results: Dict[str, bool] = {}

    # ------------------------------------------------------------------
    # Basic queue operations
    # ------------------------------------------------------------------
    def add_job(self, job_id: str, data: dict) -> None:
        self._jobs[job_id] = data
        self._status[job_id] = "pending"
        self._retry_count.setdefault(job_id, 0)
        self._backoff_delays.setdefault(job_id, [])

    def get_job(self, job_id: str) -> dict:
        return self._jobs[job_id]

    def remove_job(self, job_id: str) -> None:
        self._jobs.pop(job_id, None)
        self._status.pop(job_id, None)
        self._retry_count.pop(job_id, None)
        self._backoff_delays.pop(job_id, None)
        self._results.pop(job_id, None)

    # ------------------------------------------------------------------
    # Introspection helpers
    # ------------------------------------------------------------------
    def get_retry_count(self, job_id: str) -> int:
        return self._retry_count.get(job_id, 0)

    def get_backoff_delays(self, job_id: str) -> List[float]:
        return list(self._backoff_delays.get(job_id, []))

    def get_status(self, job_id: str) -> str:
        return self._status.get(job_id, "missing")

    def get_result(self, job_id: str) -> Any:
        return self._results.get(job_id)

    def pending_jobs(self) -> List[str]:
        return [jid for jid, st in self._status.items() if st == "pending"]

    # ------------------------------------------------------------------
    # Retry machinery
    # ------------------------------------------------------------------
    def _backoff_delay(self, attempt: int) -> float:
        """Exponential backoff: 1s after attempt 1, 2s after 2, 4s after 3."""
        return self.BASE_DELAY * (2 ** (attempt - 1))

    def process_job(self, job_id: str, processor: Callable[[dict], Any]) -> bool:
        """
        Run `processor(data)` for `job_id`, retrying on any exception.

        Makes up to MAX_ATTEMPTS (4) total attempts. After each failed attempt
        the exponential backoff delay (1s, 2s, 4s) is recorded in
        `self._backoff_delays[job_id]` instead of sleeping, and the per-job
        retry counter is incremented.

        Returns True if any attempt succeeded, False if all 4 attempts raised.
        """
        if job_id not in self._jobs:
            raise KeyError(f"unknown job_id: {job_id!r}")

        data = self._jobs[job_id]
        delays = self._backoff_delays.setdefault(job_id, [])

        for attempt in range(1, self.MAX_ATTEMPTS + 1):
            try:
                result = processor(data)
            except Exception:
                if attempt < self.MAX_ATTEMPTS:
                    delay = self._backoff_delay(attempt)
                    delays.append(delay)
                    self._retry_count[job_id] = self.get_retry_count(job_id) + 1
                    if self.SLEEP_ENABLED:
                        time.sleep(delay)
                    continue
                self._status[job_id] = "failed"
                self._results[job_id] = False
                return False

            self._retry_count[job_id] = self.get_retry_count(job_id)
            self._status[job_id] = "completed"
            self._results[job_id] = True
            return True

        return False

    # ------------------------------------------------------------------
    # Alias requested by the spec's "retry" wording
    # ------------------------------------------------------------------
    def retry(self, job_id: str, processor: Callable[[dict], Any]) -> bool:
        return self.process_job(job_id, processor)