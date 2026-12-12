"""In-memory job queue with retry + exponential backoff bookkeeping.

Standard library only.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Tuple

MAX_ATTEMPTS = 4          # initial attempt + 3 retries
BASE_DELAY = 1.0          # seconds; backoff is base * 2 ** (attempt - 1) -> 1, 2, 4
JobData = Dict[str, Any]
Processor = Callable[[JobData], Any]


class JobQueue:
    """Stores jobs and runs them through a processor with retries."""

    def __init__(
        self,
        max_attempts: int = MAX_ATTEMPTS,
        base_delay: float = BASE_DELAY,
        sleeper: Optional[Callable[[float], None]] = None,
    ) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")

        self._jobs: Dict[str, JobData] = {}
        self._max_attempts = max_attempts
        self._base_delay = base_delay
        # Real sleeping is disabled by default; delays are only recorded.
        self._sleeper = sleeper

        # Per-job bookkeeping.
        self._attempt_counts: Dict[str, int] = {}   # total attempts made
        self._retry_counts: Dict[str, int] = {}     # retries after the first attempt
        self._delays: Dict[str, List[float]] = {}   # recorded backoff delays
        self._errors: Dict[str, List[str]] = {}     # last error message per attempt
        self._results: Dict[str, bool] = {}         # success of the last run
        self._sleep_log: List[Tuple[str, float]] = []  # (job_id, delay) recorded

    # ------------------------------------------------------------------ jobs

    def add_job(self, job_id: str, data: JobData) -> None:
        """Register a job. Raises KeyError if the id is already taken."""
        if job_id in self._jobs:
            raise KeyError(f"duplicate job_id: {job_id!r}")
        self._jobs[job_id] = dict(data)

    def get_job(self, job_id: str) -> JobData:
        return dict(self._jobs[job_id])

    def remove_job(self, job_id: str) -> None:
        del self._jobs[job_id]

    def __contains__(self, job_id: str) -> bool:
        return job_id in self._jobs

    # ------------------------------------------------------------- processing

    def process_job(self, job_id: str, processor: Processor) -> bool:
        """Run ``processor(data)`, retrying up to ``max_attempts`` times.

        Returns True as soon as one attempt succeeds, False if every attempt
        raised. Backoff delays are computed and recorded, never slept on.
        """
        if job_id not in self._jobs:
            raise KeyError(f"unknown job_id: {job_id!r}")

        data = self._jobs[job_id]

        attempts = 0
        delays: List[float] = []
        errors: List[str] = []
        succeeded = False

        while attempts < self._max_attempts:
            attempts += 1
            try:
                processor(data)
            except Exception as exc:  # noqa: BLE001 - any failure is retryable
                errors.append(f"{type(exc).__name__}: {exc}")
                if attempts < self._max_attempts:
                    delay = self._base_delay * (2 ** (attempts - 1))  # 1, 2, 4
                    delays.append(delay)
                    self._record_sleep(job_id, delay)
            else:
                succeeded = True
                break

        self._attempt_counts[job_id] = attempts
        self._retry_counts[job_id] = attempts - 1
        self._delays[job_id] = delays
        self._errors[job_id] = errors
        self._results[job_id] = succeeded
        return succeeded

    def _record_sleep(self, job_id: str, delay: float) -> None:
        """Record a delay; optionally hand it to an injected sleeper (tests)."""
        self._sleep_log.append((job_id, delay))
        if self._sleeper is not None:
            self._sleeper(delay)

    # -------------------------------------------------------------- reporting

    def attempt_count(self, job_id: str) -> int:
        return self._attempt_counts.get(job_id, 0)

    def retry_count(self, job_id: str) -> int:
        """How many retries this job needed (0 if it passed first try)."""
        return self._retry_counts.get(job_id, 0)

    def backoff_delays(self, job_id: str) -> List[float]:
        """The delays that would have been slept between attempts."""
        return list(self._delays.get(job_id, []))

    def last_errors(self, job_id: str) -> List[str]:
        return list(self._errors.get(job_id, []))

    def last_result(self, job_id: str) -> Optional[bool]:
        return self._results.get(job_id)

    def sleep_log(self) -> List[Tuple[str, float]]:
        return list(self._sleep_log)

    def reset(self, job_id: str) -> None:
        """Clear retry bookkeeping for a job so it can be reprocessed."""
        self._attempt_counts.pop(job_id, None)
        self._retry_counts.pop(job_id, None)
        self._delays.pop(job_id, None)
        self._errors.pop(job_id, None)
        self._results.pop(job_id, None)