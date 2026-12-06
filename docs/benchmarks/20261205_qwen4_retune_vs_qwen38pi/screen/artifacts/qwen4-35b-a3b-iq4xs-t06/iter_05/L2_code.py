"""JobQueue with bounded, non-blocking retry support (standard library only)."""

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Deque, Dict, List, Optional


@dataclass
class JobStats:
    """Per-job retry bookkeeping."""

    job_id: str
    attempts: int = 0
    retries: int = 0
    backoff_delays: List[float] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    succeeded: bool = False

    @property
    def total_backoff(self) -> float:
        return sum(self.backoff_delays)

    def reset(self) -> None:
        self.attempts = 0
        self.retries = 0
        self.backoff_delays.clear()
        self.errors.clear()
        self.succeeded = False


class UnknownJobError(KeyError):
    pass


class JobQueue:
    MAX_ATTEMPTS = 4          # initial attempt + 3 retries
    BACKOFF_BASE = 1.0        # 1s, 2s, 4s

    def __init__(
        self,
        max_attempts: Optional[int] = None,
        backoff_base: Optional[float] = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.max_attempts = (
            self.MAX_ATTEMPTS if max_attempts is None else int(max_attempts)
        )
        self.backoff_base = (
            self.BACKOFF_BASE if backoff_base is None else float(backoff_base)
        )
        self._clock = clock
        self._jobs: Dict[str, Any] = {}
        self._stats: Dict[str, JobStats] = {}
        self._order: Deque[str] = deque()
        self._lock = threading.RLock()

    # ------------------------------------------------------------------ #
    # Queue management
    # ------------------------------------------------------------------ #
    def add_job(self, job_id: str, data: Any) -> None:
        with self._lock:
            if job_id not in self._jobs:
                self._order.append(job_id)
            self._jobs[job_id] = data
            self._stats.setdefault(job_id, JobStats(job_id=job_id))

    def get_data(self, job_id: str) -> Any:
        with self._lock:
            try:
                return self._jobs[job_id]
            except KeyError:
                raise UnknownJobError(job_id) from None

    def job_ids(self) -> List[str]:
        with self._lock:
            return list(self._order)

    def stats(self, job_id: str) -> JobStats:
        with self._lock:
            try:
                return self._stats[job_id]
            except KeyError:
                raise UnknownJobError(job_id) from None

    def retry_count(self, job_id: str) -> int:
        with self._lock:
            try:
                return self._stats[job_id].retries
            except KeyError:
                raise UnknownJobError(job_id) from None

    def backoff_delays(self, job_id: str) -> List[float]:
        with self._lock:
            try:
                return list(self._stats[job_id].backoff_delays)
            except KeyError:
                raise UnknownJobError(job_id) from None

    def reset_job(self, job_id: str) -> None:
        with self._lock:
            try:
                self._stats[job_id].reset()
            except KeyError:
                raise UnknownJobError(job_id) from None

    # ------------------------------------------------------------------ #
    # Retry machinery
    # ------------------------------------------------------------------ #
    def _backoff_delay(self, failed_attempt: int) -> float:
        """Exponential backoff: 1s, 2s, 4s for the 1st, 2nd, 3rd failure."""
        return self.backoff_base * (2 ** (failed_attempt - 1))

    def _wait(self, delay: float) -> None:
        """Backoff hook: delays are recorded, never slept on."""

    def process_job(self, job_id: str, processor: Callable[[Any], Any]) -> bool:
        """Run `processor(data)` with up to 4 attempts and exponential backoff.

        Returns True on the first successful attempt, False if all attempts
        raise.  Delays are stored on the job's stats instead of sleeping.
        """
        with self._lock:
            try:
                data = self._jobs[job_id]
            except KeyError:
                raise UnknownJobError(job_id) from None
            stats = self._stats.setdefault(job_id, JobStats(job_id=job_id))
            stats.reset()

        last_error: Optional[BaseException] = None

        for attempt in range(1, self.max_attempts + 1):
            stats.attempts = attempt
            stats.retries = attempt - 1
            try:
                processor(data)
            except Exception as exc:  # noqa: BLE001 - any failure triggers retry
                last_error = exc
                with self._lock:
                    stats.errors.append(f"{type(exc).__name__}: {exc}")
                if attempt >= self.max_attempts:
                    break
                delay = self._backoff_delay(attempt)
                with self._lock:
                    stats.backoff_delays.append(delay)
                self._wait(delay)
            else:
                with self._lock:
                    stats.succeeded = True
                    stats.retries = attempt - 1
                return True

        with self._lock:
            stats.succeeded = False
        self._last_error = last_error
        return False

    # Alias requested by the "retry method" description.
    def retry(self, job_id: str, processor: Callable[[Any], Any]) -> bool:
        return self.process_job(job_id, processor)

    @property
    def last_error(self) -> Optional[BaseException]:
        return getattr(self, "_last_error", None)

    def __len__(self) -> int:
        with self._lock:
            return len(self._jobs)

    def __contains__(self, job_id: object) -> bool:
        with self._lock:
            return job_id in self._jobs

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(jobs={len(self._jobs)}, "
            f"max_attempts={self.max_attempts}, backoff_base={self.backoff_base})"
        )