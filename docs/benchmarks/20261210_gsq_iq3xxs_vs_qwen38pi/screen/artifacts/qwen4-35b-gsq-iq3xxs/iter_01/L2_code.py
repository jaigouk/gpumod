"""JobQueue with bounded retry support (standard library only)."""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

Processor = Callable[[Dict[str, Any]], Any]

MAX_ATTEMPTS: int = 4
BACKOFF_DELAYS: Tuple[float, ...] = (1.0, 2.0, 4.0)


class JobQueue:
    """A queue of jobs that retries failing processors with recorded backoff."""

    def __init__(
        self,
        max_attempts: int = MAX_ATTEMPTS,
        backoffs: Sequence[float] = BACKOFF_DELAYS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        if not backoffs:
            raise ValueError("backoffs must not be empty")

        self._max_attempts = max_attempts
        self._backoffs: Tuple[float, ...] = tuple(backoffs)
        self._clock = clock

        self._data: Dict[str, Dict[str, Any]] = {}
        self._attempts: Dict[str, int] = {}
        self._retry_delays: Dict[str, List[float]] = {}
        self._errors: Dict[str, Dict[int, BaseException]] = {}
        self._succeeded: Dict[str, bool] = {}
        self._started_at: Dict[str, float] = {}

    # ------------------------------------------------------------------ add

    def add_job(self, job_id: str, data: Dict[str, Any]) -> None:
        if job_id in self._data:
            raise ValueError(f"duplicate job id: {job_id!r}")
        self._data[job_id] = dict(data)
        self._attempts[job_id] = 0
        self._retry_delays[job_id] = []
        self._errors[job_id] = {}
        self._succeeded[job_id] = False
        self._started_at[job_id] = self._clock()

    # --------------------------------------------------------------- process

    def process_job(self, job_id: str, processor: Processor) -> bool:
        """Run `processor` on the job's data, retrying up to MAX_ATTEMPTS times.

        Delays are recorded as data; nothing is ever actually slept on.
        Returns True on the first successful attempt, False if every attempt
        raised.
        """
        try:
            data = self._data[job_id]
        except KeyError:
            raise KeyError(f"unknown job id: {job_id!r}") from None

        for attempt in range(1, self._max_attempts + 1):
            self._attempts[job_id] = attempt
            try:
                processor(data)
            except Exception as exc:  # noqa: BLE001 - any failure is retried
                self._errors[job_id][attempt] = exc
                if attempt < self._max_attempts:
                    index = min(attempt - 1, len(self._backoffs) - 1)
                    self._retry_delays[job_id].append(self._backoffs[index])
                continue
            else:
                self._succeeded[job_id] = True
                return True

        self._succeeded[job_id] = False
        return False

    # ------------------------------------------------------------ introspect

    def retry_count(self, job_id: str) -> int:
        """Number of retries attempted for this job (0 if it never ran)."""
        self._require(job_id)
        return max(0, self._attempts[job_id] - 1)

    def attempt_count(self, job_id: str) -> int:
        self._require(job_id)
        return self._attempts[job_id]

    def recorded_delays(self, job_id: str) -> List[float]:
        """Backoff delays that would have been slept, in seconds."""
        self._require(job_id)
        return list(self._retry_delays[job_id])

    def errors(self, job_id: str) -> Dict[int, BaseException]:
        self._require(job_id)
        return dict(self._errors[job_id])

    def last_error(self, job_id: str) -> Optional[BaseException]:
        self._require(job_id)
        errors = self._errors[job_id]
        return errors[max(errors)] if errors else None

    def succeeded(self, job_id: str) -> bool:
        self._require(job_id)
        return self._succeeded[job_id]

    def job_ids(self) -> List[str]:
        return list(self._data)

    def __contains__(self, job_id: object) -> bool:
        return job_id in self._data

    def __len__(self) -> int:
        return len(self._data)

    def _require(self, job_id: str) -> None:
        if job_id not in self._data:
            raise KeyError(f"unknown job id: {job_id!r}")