from __future__ import annotations

import threading
from typing import Any, Callable, Dict, List, Optional


class JobQueue:
    """Job queue with retry support and recorded (not performed) backoff delays."""

    MAX_ATTEMPTS = 4          # initial attempt + 3 retries
    BASE_DELAY = 1.0          # seconds
    BACKOFF_FACTOR = 2.0      # exponential: 1s, 2s, 4s

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._jobs: Dict[str, dict] = {}
        self._retry_counts: Dict[str, int] = {}
        self._recorded_delays: Dict[str, List[float]] = {}
        self._results: Dict[str, bool] = {}
        self._last_exception: Dict[str, Optional[BaseException]] = {}
        self._sleep_log: List[float] = []  # delays that *would* have been slept

    # ------------------------------------------------------------------ jobs

    def add_job(self, job_id: str, data: dict) -> None:
        with self._lock:
            self._jobs[job_id] = data
            self._retry_counts.setdefault(job_id, 0)
            self._recorded_delays.setdefault(job_id, [])
            self._results.setdefault(job_id, None)  # type: ignore[arg-type]
            self._last_exception.setdefault(job_id, None)

    def get_data(self, job_id: str) -> dict:
        with self._lock:
            return self._jobs[job_id]

    # ------------------------------------------------------------- processing

    def process_job(self, job_id: str, processor: Callable[[dict], Any]) -> bool:
        with self._lock:
            if job_id not in self._jobs:
                raise KeyError(f"unknown job_id: {job_id!r}")
            data = self._jobs[job_id]

        attempts = 0
        last_error: Optional[BaseException] = None

        while attempts < self.MAX_ATTEMPTS:
            attempts += 1
            try:
                processor(data)
            except Exception as exc:
                last_error = exc
                if attempts >= self.MAX_ATTEMPTS:
                    break
                delay = self.BASE_DELAY * (self.BACKOFF_FACTOR ** (attempts - 1))
                with self._lock:
                    self._retry_counts[job_id] += 1
                    self._recorded_delays[job_id].append(delay)
                    self._sleep_log.append(delay)
                # no sleep performed; delay recorded only
            else:
                with self._lock:
                    self._results[job_id] = True
                    self._last_exception[job_id] = None
                return True

        with self._lock:
            self._results[job_id] = False
            self._last_exception[job_id] = last_error
        return False

    # --------------------------------------------------------------- queries

    def retry_count(self, job_id: str) -> int:
        with self._lock:
            return self._retry_counts.get(job_id, 0)

    def recorded_delays(self, job_id: str) -> List[float]:
        with self._lock:
            return list(self._recorded_delays.get(job_id, []))

    def result(self, job_id: str) -> Optional[bool]:
        with self._lock:
            return self._results.get(job_id)

    def last_exception(self, job_id: str) -> Optional[BaseException]:
        with self._lock:
            return self._last_exception.get(job_id)

    def sleep_log(self) -> List[float]:
        with self._lock:
            return list(self._sleep_log)