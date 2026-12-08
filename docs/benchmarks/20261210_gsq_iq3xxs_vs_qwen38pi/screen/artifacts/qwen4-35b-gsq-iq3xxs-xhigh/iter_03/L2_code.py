from __future__ import annotations

import time
from typing import Any, Callable, Dict, List, Optional


class JobQueue:
    """Job queue with bounded retries and recorded (non-blocking) backoff."""

    MAX_ATTEMPTS = 4          # 1 initial attempt + 3 retries
    BASE_DELAY = 1.0          # seconds; schedule is 1, 2, 4

    def __init__(self, sleeper: Optional[Callable[[float], None]] = None) -> None:
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._retry_counts: Dict[str, int] = {}
        self._attempts: Dict[str, int] = {}
        self._delays: Dict[str, List[float]] = {}
        self._errors: Dict[str, Optional[BaseException]] = {}
        self._status: Dict[str, str] = {}
        self._order: List[str] = []
        self._sleeper = sleeper        # None => never actually sleep
        self.backoff_log: List[Dict[str, Any]] = []

    # ---------------- queue basics ----------------

    def add_job(self, job_id: str, data: Dict[str, Any]) -> None:
        self._jobs[job_id] = data
        self._retry_counts.setdefault(job_id, 0)
        self._attempts.setdefault(job_id, 0)
        self._delays.setdefault(job_id, [])
        self._errors.setdefault(job_id, None)
        self._status[job_id] = "pending"
        if job_id not in self._order:
            self._order.append(job_id)

    def get_job(self, job_id: str) -> Dict[str, Any]:
        return self._jobs[job_id]

    def retry_count(self, job_id: str) -> int:
        return self._retry_counts.get(job_id, 0)

    def attempt_count(self, job_id: str) -> int:
        return self._attempts.get(job_id, 0)

    def recorded_delays(self, job_id: str) -> List[float]:
        return list(self._delays.get(job_id, []))

    def last_error(self, job_id: str) -> Optional[BaseException]:
        return self._errors.get(job_id)

    def status(self, job_id: str) -> str:
        return self._status.get(job_id, "unknown")

    def jobs(self) -> List[str]:
        return list(self._order)

    # ---------------- retry logic ----------------

    def backoff_delay(self, attempt: int) -> float:
        """Delay preceding retry number `attempt` (1-indexed): 1s, 2s, 4s."""
        return self.BASE_DELAY * (2 ** (attempt - 1))

    def _sleep(self, delay: float) -> None:
        # Delays are recorded as data; never block unless a sleeper is given.
        if self._sleeper is not None:
            self._sleeper(delay)

    def process_job(self, job_id: str, processor: Callable[[Dict[str, Any]], Any]) -> bool:
        data = self._jobs[job_id]  # KeyError if the job is unknown
        last_error: Optional[BaseException] = None

        for attempt in range(1, self.MAX_ATTEMPTS + 1):
            self._attempts[job_id] = attempt
            try:
                processor(data)
            except Exception as exc:
                last_error = exc
                if attempt == self.MAX_ATTEMPTS:
                    break
                delay = self.backoff_delay(attempt)
                self._retry_counts[job_id] += 1
                self._delays[job_id].append(delay)
                self.backoff_log.append(
                    {"job_id": job_id, "attempt": attempt, "delay": delay, "error": repr(exc)}
                )
                self._sleep(delay)
            else:
                self._status[job_id] = "done"
                self._errors[job_id] = None
                return True

        self._status[job_id] = "failed"
        self._errors[job_id] = last_error
        return False