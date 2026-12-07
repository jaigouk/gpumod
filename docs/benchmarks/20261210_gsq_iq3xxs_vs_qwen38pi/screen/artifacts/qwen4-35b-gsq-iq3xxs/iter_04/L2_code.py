from __future__ import annotations

import time
from typing import Any, Callable, Dict, List, Optional, Tuple

__all__ = ["JobQueue", "JobFailure"]


class JobFailure(Exception):
    """Raised by JobQueue.process_job when every attempt failed."""

    def __init__(self, job_id: str, errors: List[BaseException]) -> None:
        self.job_id = job_id
        self.errors = errors
        super().__init__(f"job {job_id!r} failed after {len(errors)} attempts")


class JobQueue:
    """
    A minimal job queue with retry support.

    - `add_job(job_id, data)` stores the payload.
    - `process_job(job_id, processor)` runs `processor(data)` with up to
      MAX_ATTEMPTS total attempts (1 initial + 3 retries), using exponential
      backoff (1s, 2s, 4s). Delays are *recorded*, never slept, unless a
      `sleeper` callable is injected.
    - Retry counts and recorded delays are tracked per job.
    """

    MAX_ATTEMPTS: int = 4
    BASE_DELAY: float = 1.0

    def __init__(self, sleeper: Optional[Callable[[float], None]] = None) -> None:
        self._jobs: Dict[str, Any] = {}
        self._retry_counts: Dict[str, int] = {}
        self._delays: Dict[str, List[float]] = {}
        self._errors: Dict[str, List[BaseException]] = {}
        self._attempts: Dict[str, int] = {}
        self._results: Dict[str, bool] = {}
        self._sleeper = sleeper  # None => do not actually sleep

    # ------------------------------------------------------------------ #
    # Queue management
    # ------------------------------------------------------------------ #
    def add_job(self, job_id: str, data: dict) -> None:
        self._jobs[job_id] = data
        self._retry_counts[job_id] = 0
        self._delays[job_id] = []
        self._errors[job_id] = []
        self._attempts[job_id] = 0
        self._results[job_id] = False

    def get_job(self, job_id: str) -> Any:
        self._require(job_id)
        return self._jobs[job_id]

    def pending(self) -> List[str]:
        return [job_id for job_id, ok in self._results.items() if not ok]

    # ------------------------------------------------------------------ #
    # Introspection
    # ------------------------------------------------------------------ #
    def retry_count(self, job_id: str) -> int:
        self._require(job_id)
        return self._retry_counts[job_id]

    def attempt_count(self, job_id: str) -> int:
        self._require(job_id)
        return self._attempts[job_id]

    def recorded_delays(self, job_id: str) -> List[float]:
        self._require(job_id)
        return list(self._delays[job_id])

    def errors(self, job_id: str) -> List[BaseException]:
        self._require(job_id)
        return list(self._errors[job_id])

    def stats(self, job_id: str) -> Dict[str, Any]:
        self._require(job_id)
        return {
            "job_id": job_id,
            "success": self._results[job_id],
            "attempts": self._attempts[job_id],
            "retries": self._retry_counts[job_id],
            "delays": list(self._delays[job_id]),
            "errors": list(self._errors[job_id]),
        }

    # ------------------------------------------------------------------ #
    # Retry logic
    # ------------------------------------------------------------------ #
    def backoff_delay(self, retry_index: int) -> float:
        """
        Exponential backoff for the delay *before* retry number `retry_index`
        (1-based): retry 1 -> 1s, retry 2 -> 2s, retry 3 -> 4s.
        """
        if retry_index < 1:
            raise ValueError("retry_index must be >= 1")
        return self.BASE_DELAY * (2 ** (retry_index - 1))

    def retry(self, job_id: str, processor: Callable[[dict], Any]) -> Tuple[bool, int]:
        """
        Run the remaining attempts for a job. Returns `(succeeded, attempts)`.
        """
        self._require(job_id)
        data = self._jobs[job_id]
        last_error: Optional[BaseException] = None

        for attempt in range(1, self.MAX_ATTEMPTS + 1):
            self._attempts[job_id] = attempt
            try:
                processor(data)
            except Exception as exc:  # noqa: BLE001 - retry on any exception
                last_error = exc
                self._errors[job_id].append(exc)
                if attempt < self.MAX_ATTEMPTS:
                    delay = self.backoff_delay(attempt)
                    self._delays[job_id].append(delay)
                    self._retry_counts[job_id] += 1
                    self._pause(delay)
                continue
            else:
                self._results[job_id] = True
                return True, attempt

        return False, self.MAX_ATTEMPTS

    def process_job(self, job_id: str, processor: Callable[[dict], Any]) -> bool:
        """
        Process `job_id` with `processor(data)`, retrying on any exception.

        Up to MAX_ATTEMPTS (4) total attempts: 1 initial + 3 retries, with
        exponential backoff delays of 1s, 2s, 4s that are recorded rather than
        slept. Returns True if any attempt succeeds, False otherwise.
        """
        self._require(job_id)
        succeeded, _ = self.retry(job_id, processor)
        if not succeeded:
            raise_job_failure = self._errors[job_id]
            self._failures.append(JobFailure(job_id, list(raise_job_failure)))
        return succeeded

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #
    _failures: List[JobFailure]

    def _pause(self, delay: float) -> None:
        if self._sleeper is not None:
            self._sleeper(delay)

    def _require(self, job_id: str) -> None:
        if job_id not in self._jobs:
            raise KeyError(f"unknown job_id: {job_id!r}")

    # `_failures` needs to exist before first use
    def __new__(cls, *args: Any, **kwargs: Any) -> "JobQueue":
        instance = super().__new__(cls)
        return instance