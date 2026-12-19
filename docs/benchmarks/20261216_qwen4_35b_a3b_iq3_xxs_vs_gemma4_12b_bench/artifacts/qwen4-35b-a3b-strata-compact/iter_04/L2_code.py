import time
from typing import Callable, Dict, Any, Optional


class JobQueue:
    """A simple job queue with retry-on-failure processing."""

    MAX_ATTEMPTS = 4          # initial attempt + 3 retries
    BASE_DELAY = 1.0          # seconds; delays are 1s, 2s, 4s
    MAX_DELAY = 4.0

    def __init__(self) -> None:
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._retry_counts: Dict[str, int] = {}
        self._backoff_delays: Dict[str, list] = {}
        self._status: Dict[str, str] = {}

    # ------------------------------------------------------------------ #

    def add_job(self, job_id: str, data: Dict[str, Any]) -> None:
        """Store a job payload under `job_id`."""
        self._jobs[job_id] = data
        self._retry_counts[job_id] = 0
        self._backoff_delays[job_id] = []
        self._status[job_id] = "pending"

    # ------------------------------------------------------------------ #

    def process_job(self, job_id: str, processor: Callable[[Dict[str, Any]], Any]) -> bool:
        """
        Run `processor(data)` for `job_id`, retrying on any exception.

        * At most MAX_ATTEMPTS (4) total attempts.
        * Exponential backoff of 1s, 2s, 4s between attempts is computed and
          recorded (never actually slept).
        * Returns True on the first successful attempt, False if all attempts fail.
        """
        data = self._jobs.get(job_id)
        if data is None:
            self._status[job_id] = "missing"
            return False

        delays: list = []
        attempts = 0

        while attempts < self.MAX_ATTEMPTS:
            attempts += 1
            try:
                processor(data)
            except Exception:
                # Failed attempt: record state and backoff, then continue.
                self._retry_counts[job_id] = attempts - 1
                self._status[job_id] = "retrying"
                if attempts < self.MAX_ATTEMPTS:
                    delay = self._backoff_delay(attempts - 1)
                    delays.append(delay)
                    self._backoff_delays[job_id].append(delay)
                continue

            # Success
            self._retry_counts[job_id] = attempts - 1
            self._backoff_delays[job_id] = delays
            self._status[job_id] = "done"
            return True

        # All attempts exhausted
        self._retry_counts[job_id] = self.MAX_ATTEMPTS - 1
        self._backoff_delays[job_id] = delays
        self._status[job_id] = "failed"
        return False

    # ------------------------------------------------------------------ #

    def _backoff_delay(self, retry_index: int) -> float:
        """Exponential backoff: 1s, 2s, 4s (capped at MAX_DELAY)."""
        return min(self.BASE_DELAY * (2 ** retry_index), self.MAX_DELAY)

    # ------------------------------------------------------------------ #

    def retry_count(self, job_id: str) -> int:
        return self._retry_counts.get(job_id, 0)

    def backoff_delays(self, job_id: str) -> list:
        return list(self._backoff_delays.get(job_id, []))

    def status(self, job_id: str) -> str:
        return self._status.get(job_id, "unknown")