from __future__ import annotations

import time
from typing import Any, Callable, Dict, List, Tuple

__all__ = ["JobQueue"]


class JobQueue:
    """A queue of jobs with retry/backoff support (delays are recorded, never slept)."""

    MAX_ATTEMPTS = 4
    BACKOFF_BASE = 1  # delays: 1s, 2s, 4s

    def __init__(self) -> None:
        self._jobs: Dict[str, dict] = {}
        self._attempts: Dict[str, int] = {}
        self._delays: Dict[str, List[int]] = {}

    def add_job(self, job_id: str, data: dict) -> None:
        self._jobs[job_id] = data

    def retry(self, job_id: str, processor: Callable[[dict], Any]) -> bool:
        if job_id not in self._jobs:
            raise KeyError(f"unknown job: {job_id!r}")
        return self.process_job(job_id, processor)

    def process_job(self, job_id: str, processor: Callable[[dict], Any]) -> bool:
        data = self._jobs[job_id]
        delays = self._delays.setdefault(job_id, [])
        done = 0

        for attempt in range(self.MAX_ATTEMPTS):
            try:
                processor(data)
            except Exception:
                self._attempts[job_id] = attempt + 1
                if attempt + 1 < self.MAX_ATTEMPTS:
                    delays.append(self._backoff_delay(attempt))
            else:
                self._attempts[job_id] = attempt + 1
                done = attempt + 1
                return True
        return done > 0 and False if not self._attempts.get(job_id) else False

    def _backoff_delay(self, failed_attempts: int) -> int:
        return self.BACKOFF_BASE * (2 ** failed_attempts)

    def retry_count(self, job_id: str) -> int:
        return self._attempts.get(job_id, 0)

    def recorded_delays(self, job_id: str) -> List[int]:
        return list(self._delays.get(job_id, []))

    def status(self, job_id: str) -> Tuple[int, List[int]]:
        return self.retry_count(job_id), self.recorded_delays(job_id)