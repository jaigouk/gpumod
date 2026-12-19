"""JobQueue with bounded, non-blocking retry support (standard library only)."""

from __future__ import annotations

import threading
from typing import Any, Callable, Dict, List, Optional

__all__ = ["JobQueue", "JobNotFoundError", "BASE_DELAY_SECONDS", "MAX_ATTEMPTS"]

BASE_DELAY_SECONDS: float = 1.0
MAX_ATTEMPTS: int = 4  # 1 initial attempt + 3 retries
BACKOFF_BASE: int = 2


class JobNotFoundError(KeyError):
    """Raised when a job id has not been added to the queue."""


class JobQueue:
    """A queue of jobs that retries failing processors with exponential backoff.

    Delays are recorded as data and are never actually slept on; an optional
    ``delay_hook`` allows a test harness to observe or fake the waits.
    """

    def __init__(
        self,
        base_delay: float = BASE_DELAY_SECONDS,
        max_attempts: int = MAX_ATTEMPTS,
        backoff_base: int = BACKOFF_BASE,
        delay_hook: Optional[Callable[[float], None]] = None,
    ) -> None:
        self._jobs: Dict[str, Any] = {}
        self._attempts: Dict[str, int] = {}
        self._retries: Dict[str, int] = {}
        self._delays: Dict[str, List[float]] = {}
        self._results: Dict[str, bool] = {}
        self._errors: Dict[str, List[str]] = {}

        self.base_delay = base_delay
        self.max_attempts = max(1, max_attempts)
        self.backoff_base = backoff_base
        self.delay_hook = delay_hook

        self._lock = threading.RLock()

    # -- queue management -------------------------------------------------

    def add_job(self, job_id: str, data: Any = None) -> None:
        """Register ``job_id`` with its payload ``data``."""
        with self._lock:
            if job_id in self._jobs:
                raise ValueError(f"duplicate job id: {job_id!r}")
            self._jobs[job_id] = data
            self._attempts[job_id] = 0
            self._retries[job_id] = 0
            self._delays[job_id] = []
            self._errors[job_id] = []
            self._results[job_id] = False

    def remove_job(self, job_id: str) -> None:
        with self._lock:
            self._require_job(job_id)
            for table in (self._jobs, self._attempts, self._retries,
                          self._delays, self._results, self._errors):
                table.pop(job_id, None)

    def get_data(self, job_id: str) -> Any:
        with self._lock:
            self._require_job(job_id)
            return self._jobs[job_id]

    def job_ids(self) -> List[str]:
        with self._lock:
            return list(self._jobs)

    def _require_job(self, job_id: str) -> Any:
        if job_id not in self._jobs:
            raise JobNotFoundError(job_id)
        return self._jobs[job_id]

    # -- retry bookkeeping ------------------------------------------------

    def backoff_delay(self, attempt: int) -> float:
        """Delay (seconds) after failure number ``attempt`` (1-based)."""
        if attempt < 1:
            return self.base_delay
        return self.base_delay * (self.backoff_base ** (attempt - 1))

    def attempts(self, job_id: str) -> int:
        """Total processor invocations recorded for ``job_id``."""
        with self._lock:
            self._require_job(job_id)
            return self._attempts[job_id]

    def retries(self, job_id: str) -> int:
        """Number of retries (attempts - 1) recorded for ``job_id``."""
        with self._lock:
            self._require_job(job_id)
            return self._retries[job_id]

    def recorded_delays(self, job_id: str) -> List[float]:
        """Backoff delays (seconds) that were scheduled for ``job_id``."""
        with self._lock:
            self._require_job(job_id)
            return list(self._delays[job_id])

    def recorded_errors(self, job_id: str) -> List[str]:
        with self._lock:
            self._require_job(job_id)
            return list(self._errors[job_id])

    def succeeded(self, job_id: str) -> bool:
        with self._lock:
            self._require_job(job_id)
            return self._results[job_id]

    # -- processing -------------------------------------------------------

    def process_job(self, job_id: str, processor: Callable[[Any], Any]) -> bool:
        """Run ``processor(data)`` for ``job_id``, retrying on any exception.

        Makes at most ``max_attempts`` total calls (default 4). Records an
        exponential backoff delay after each failure but never sleeps.
        Returns ``True`` if any attempt succeeded, ``False`` if all failed.
        """
        with self._lock:
            data = self._require_job(job_id)
            self._attempts[job_id] = 0
            self._retries[job_id] = 0
            self._delays[job_id] = []
            self._errors[job_id] = []
            self._results[job_id] = False

        for attempt in range(1, self.max_attempts + 1):
            with self._lock:
                self._attempts[job_id] = attempt
                self._retries[job_id] = attempt - 1

            try:
                processor(data)
            except Exception as exc:
                with self._lock:
                    self._errors[job_id].append(
                        f"attempt {attempt}: {type(exc).__name__}: {exc}"
                    )
                    if attempt >= self.max_attempts:
                        self._results[job_id] = False
                        return False
                    delay = self.backoff_delay(attempt)
                    self._delays[job_id].append(delay)
                if self.delay_hook is not None:
                    self.delay_hook(delay)
            else:
                with self._lock:
                    self._results[job_id] = True
                return True

        with self._lock:
            self._results[job_id] = False
        return False

    def process_all(self, processor: Callable[[Any], Any]) -> Dict[str, bool]:
        """Process every queued job; return a ``job_id -> succeeded`` mapping."""
        return {job_id: self.process_job(job_id, processor)
                for job_id in self.job_ids()}

    def __repr__(self) -> str:  # pragma: no cover - debug helper
        with self._lock:
            return (f"<JobQueue jobs={len(self._jobs)} "
                    f"retries={sum(self._retries.values())} "
                    f"delays={sum(len(d) for d in self._delays.values())}>")