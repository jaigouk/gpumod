"""Job queue with recorded (non-blocking) exponential-backoff retries."""

from __future__ import annotations

import threading
from typing import Callable, Dict, List

MAX_ATTEMPTS = 4          # initial attempt + 3 retries
BASE_DELAY = 1.0          # first backoff, in seconds
BACKOFF_FACTOR = 2.0      # 1s, 2s, 4s


class JobQueue:
    def __init__(self) -> None:
        self._jobs: Dict[str, dict] = {}
        self._retry_counts: Dict[str, int] = {}
        self._backoff_delays: Dict[str, List[float]] = {}
        self._lock = threading.RLock()

    def add_job(self, job_id: str, data: dict) -> None:
        with self._lock:
            self._jobs[job_id] = data
            self._retry_counts.setdefault(job_id, 0)
            self._backoff_delays.setdefault(job_id, [])

    def retry_count(self, job_id: str) -> int:
        with self._lock:
            return self._retry_counts.get(job_id, 0)

    def backoff_delays(self, job_id: str) -> List[float]:
        with self._lock:
            return list(self._backoff_delays.get(job_id, []))

    def process_job(self, job_id: str, processor: Callable) -> bool:
        with self._lock:
            if job_id not in self._jobs:
                raise KeyError(f"unknown job_id: {job_id!r}")
            data = self._jobs[job_id]

        delays: List[float] = []
        attempt = 0

        while True:
            try:
                processor(data)
                break
            except Exception:
                attempt += 1
                if attempt >= MAX_ATTEMPTS:
                    break
                delay = BASE_DELAY * (BACKOFF_FACTOR ** (attempt - 1))
                delays.append(delay)   # recorded, never actually slept

        with self._lock:
            self._retry_counts[job_id] = len(delays)
            self._backoff_delays[job_id] = delays

        return attempt < MAX_ATTEMPTS