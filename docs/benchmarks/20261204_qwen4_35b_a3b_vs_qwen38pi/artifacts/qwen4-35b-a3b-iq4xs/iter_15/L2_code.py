from __future__ import annotations

import threading
import time
from typing import Any, Callable, Dict, List, Optional

MAX_ATTEMPTS = 4
BASE_DELAY = 1.0


class JobQueue:
    """A minimal in-memory job queue with retry support.

    Delays are never actually slept through; they are recorded as data in
    :attr:`backoffs` so tests can assert on the backoff schedule.
    """

    def __init__(
        self,
        max_attempts: int = MAX_ATTEMPTS,
        base_delay: float = BASE_DELAY,
        sleeper: Optional[Callable[[float], None]] = None,
    ) -> None:
        self.max_attempts = max(1, int(max_attempts))
        self.base_delay = float(base_delay)
        self._sleeper = sleeper  # None => never sleep, just record

        self._lock = threading.RLock()
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._attempts: Dict[str, int] = {}
        self._backoffs: Dict[str, List[float]] = {}
        self._results: Dict[str, bool] = {}
        self._errors: Dict[str, BaseException] = {}
        self._last_result: Dict[str, Any] = {}

    # ------------------------------------------------------------------ add

    def add_job(self, job_id: str, data: Dict[str, Any]) -> None:
        with self._lock:
            self._jobs[job_id] = dict(data)
            self._attempts[job_id] = 0
            self._backoffs[job_id] = []
            self._results[job_id] = False
            self._errors.pop(job_id, None)
            self._last_result.pop(job_id, None)

    # ------------------------------------------------------------- process

    def process_job(self, job_id: str, processor: Callable[[Dict[str, Any]], Any]) -> bool:
        with self._lock:
            if job_id not in self._jobs:
                raise KeyError(f"Unknown job id: {job_id!r}")
            data = self._jobs[job_id]
            self._attempts[job_id] = 0
            self._backoffs[job_id] = []
            self._results[job_id] = False
            self._errors.pop(job_id, None)
            self._last_result.pop(job_id, None)

            attempts = 0
            for attempt in range(1, self.max_attempts + 1):
                attempts = attempt
                self._attempts[job_id] = attempt
                try:
                    result = processor(dict(data))
                except Exception as exc:  # noqa: BLE001 - retry on anything
                    self._errors[job_id] = exc
                    if attempt < self.max_attempts:
                        delay = self.base_delay * (2 ** (attempt - 1))  # 1, 2, 4
                        self._backoffs[job_id].append(delay)
                        if self._sleeper is not None:
                            self._sleeper(delay)
                        continue
                    self._results[job_id] = False
                    return False

                self._results[job_id] = True
                self._last_result[job_id] = result
                return True

            self._attempts[job_id] = attempts
            return False

    # --------------------------------------------------------------- status

    @property
    def retry_count(self) -> int:
        return sum(len(delays) for delays in self._backoffs.values())

    def get_retries(self, job_id: str) -> int:
        with self._lock:
            return len(self._backoffs.get(job_id, ()))

    def get_attempts(self, job_id: str) -> int:
        with self._lock:
            return self._attempts.get(job_id, 0)

    def get_backoffs(self, job_id: str) -> List[float]:
        with self._lock:
            return list(self._backoffs.get(job_id, ()))

    @property
    def backoffs(self) -> Dict[str, List[float]]:
        with self._lock:
            return {job_id: list(delays) for job_id, delays in self._backoffs.items()}

    def get_result(self, job_id: str) -> Optional[bool]:
        with self._lock:
            return self._results.get(job_id)

    def get_error(self, job_id: str) -> Optional[BaseException]:
        with self._lock:
            return self._errors.get(job_id)

    def get_value(self, job_id: str) -> Any:
        with self._lock:
            return self._last_result.get(job_id)

    def retry(self, job_id: str, processor: Callable[[Dict[str, Any]], Any]) -> bool:
        """Re-run a previously submitted job using the same retry policy."""
        return self.process_job(job_id, processor)