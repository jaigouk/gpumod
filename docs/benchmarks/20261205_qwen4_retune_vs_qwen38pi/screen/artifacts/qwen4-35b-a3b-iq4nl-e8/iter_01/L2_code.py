"""Job queue with bounded, non-blocking retry (exponential backoff recorded as data)."""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, List, Optional, Tuple


class JobQueue:
    """A queue of named jobs whose payloads can be processed with retries.

    Backoff delays are computed but never slept on; they are recorded so tests
    (or callers) can inspect the schedule instead of waiting on real time.
    """

    MAX_ATTEMPTS = 4          # 1 initial attempt + 3 retries
    BASE_DELAY = 1.0          # seconds; delays are 1.0, 2.0, 4.0

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._attempts: Dict[str, int] = {}
        self._backoffs: Dict[str, List[float]] = {}
        self._errors: Dict[str, List[BaseException]] = {}
        self._sleeps: List[Tuple[str, float]] = []
        self._succeeded: Dict[str, bool] = {}

    # ------------------------------------------------------------------ jobs

    def add_job(self, job_id: str, data: Dict[str, Any]) -> None:
        self._jobs[job_id] = data
        self._attempts.setdefault(job_id, 0)
        self._backoffs.setdefault(job_id, [])
        self._errors.setdefault(job_id, [])

    def get_job(self, job_id: str) -> Dict[str, Any]:
        return self._jobs[job_id]

    def remove_job(self, job_id: str) -> None:
        self._jobs.pop(job_id, None)
        self._attempts.pop(job_id, None)
        self._backoffs.pop(job_id, None)
        self._errors.pop(job_id, None)
        self._succeeded.pop(job_id, None)

    def __contains__(self, job_id: str) -> bool:
        return job_id in self._jobs

    def __len__(self) -> int:
        return len(self._jobs)

    # -------------------------------------------------------------- retries

    def delay_for(self, retry_index: int) -> float:
        """Exponential backoff: retry 0 -> 1.0s, retry 1 -> 2.0s, retry 2 -> 4.0s."""
        return self.BASE_DELAY * (2 ** retry_index)

    def process_job(self, job_id: str, processor: Callable[[Dict[str, Any]], Any]) -> bool:
        """Run `processor(data)` with retries. True on first success, else False."""
        if job_id not in self._jobs:
            raise KeyError(f"unknown job id: {job_id!r}")

        data = self._jobs[job_id]
        attempts = self._attempts.setdefault(job_id, 0)
        backoffs = self._backoffs.setdefault(job_id, [])
        errors = self._errors.setdefault(job_id, [])

        for attempt in range(1, self.MAX_ATTEMPTS + 1):
            attempts = attempt
            try:
                processor(data)
            except Exception as exc:                      # noqa: BLE001 - retry on anything
                errors.append(exc)
                self._attempts[job_id] = attempt
                if attempt < self.MAX_ATTEMPTS:
                    delay = self.delay_for(attempt - 1)
                    backoffs.append(delay)
                    self._sleeps.append((job_id, delay))  # recorded, never slept
                continue

            self._attempts[job_id] = attempt
            self._succeeded[job_id] = True
            return True

        self._succeeded[job_id] = False
        return False

    # -------------------------------------------------------------- reporting

    def attempt_count(self, job_id: str) -> int:
        """Total attempts made for `job_id` (0 if never processed)."""
        return self._attempts.get(job_id, 0)

    def retry_count(self, job_id: str) -> int:
        """Number of retries performed, excluding the initial attempt."""
        return max(0, self.attempt_count(job_id) - 1)

    def backoff_delays(self, job_id: str) -> List[float]:
        """Recorded backoff delays (seconds) for `job_id`."""
        return list(self._backoffs.get(job_id, []))

    def total_backoff(self, job_id: str) -> float:
        return sum(self._backoffs.get(job_id, []))

    def last_error(self, job_id: str) -> Optional[BaseException]:
        errors = self._errors.get(job_id) or []
        return errors[-1] if errors else None

    def errors(self, job_id: str) -> List[BaseException]:
        return list(self._errors.get(job_id, []))

    def succeeded(self, job_id: str) -> Optional[bool]:
        return self._succeeded.get(job_id)

    def recorded_sleeps(self) -> List[Tuple[str, float]]:
        """All (job_id, delay) pairs that would have been slept."""
        return list(self._sleeps)