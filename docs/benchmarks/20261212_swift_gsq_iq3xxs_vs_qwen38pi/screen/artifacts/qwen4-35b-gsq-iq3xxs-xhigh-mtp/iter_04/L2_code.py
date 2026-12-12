from __future__ import annotations

import time
from typing import Any, Callable, Dict, List, Optional

MAX_ATTEMPTS = 4          # 1 initial attempt + 3 retries
BACKOFF_BASE = 1.0        # seconds -> 1.0, 2.0, 4.0


class JobQueue:
    """A minimal job queue with bounded retries and recorded (never slept) backoff."""

    def __init__(
        self,
        max_attempts: int = MAX_ATTEMPTS,
        backoff_base: float = BACKOFF_BASE,
        sleeper: Optional[Callable[[float], None]] = None,
    ) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        self.max_attempts = max_attempts
        self.backoff_base = backoff_base
        # No-op by default: delays are recorded as data, never slept.
        self._sleeper: Callable[[float], None] = sleeper or (lambda _delay: None)

        self._jobs: Dict[str, dict] = {}
        self._attempts: Dict[str, int] = {}
        self._retry_counts: Dict[str, int] = {}
        self._backoff_delays: Dict[str, List[float]] = {}
        self._errors: Dict[str, List[BaseException]] = {}
        self._succeeded: Dict[str, bool] = {}
        self._clock: Callable[[], float] = time.monotonic

    # ---------------------------------------------------------------- setup

    def add_job(self, job_id: str, data: dict) -> None:
        if not isinstance(data, dict):
            raise TypeError("data must be a dict")
        self._jobs[job_id] = data
        self._reset_tracking(job_id)

    def _reset_tracking(self, job_id: str) -> None:
        self._attempts[job_id] = 0
        self._retry_counts[job_id] = 0
        self._backoff_delays[job_id] = []
        self._errors[job_id] = []
        self._succeeded[job_id] = False

    # ---------------------------------------------------------------- run

    def process_job(self, job_id: str, processor: Callable[[dict], Any]) -> bool:
        if job_id not in self._jobs:
            raise KeyError(f"unknown job_id: {job_id!r}")

        data = self._jobs[job_id]
        self._reset_tracking(job_id)

        for attempt in range(1, self.max_attempts + 1):
            self._attempts[job_id] = attempt
            try:
                processor(data)
            except Exception as exc:
                self._errors[job_id].append(exc)
                if attempt == self.max_attempts:
                    break
                delay = self.backoff_base * (2 ** (attempt - 1))  # 1.0, 2.0, 4.0
                self._backoff_delays[job_id].append(delay)
                self._retry_counts[job_id] += 1
                self._sleeper(delay)  # no-op by default
            else:
                self._succeeded[job_id] = True
                return True

        self._succeeded[job_id] = False
        return False

    # ---------------------------------------------------------------- introspection

    def get_data(self, job_id: str) -> dict:
        return self._jobs[job_id]

    def attempt_count(self, job_id: str) -> int:
        return self._attempts.get(job_id, 0)

    def retry_count(self, job_id: str) -> int:
        return self._retry_counts.get(job_id, 0)

    def backoff_delays(self, job_id: str) -> List[float]:
        return list(self._backoff_delays.get(job_id, []))

    def last_error(self, job_id: str) -> Optional[BaseException]:
        errors = self._errors.get(job_id) or []
        return errors[-1] if errors else None

    def errors(self, job_id: str) -> List[BaseException]:
        return list(self._errors.get(job_id, []))

    def succeeded(self, job_id: str) -> bool:
        return self._succeeded.get(job_id, False)

    def pending(self) -> List[str]:
        return [job_id for job_id, ok in self._succeeded.items() if not ok]