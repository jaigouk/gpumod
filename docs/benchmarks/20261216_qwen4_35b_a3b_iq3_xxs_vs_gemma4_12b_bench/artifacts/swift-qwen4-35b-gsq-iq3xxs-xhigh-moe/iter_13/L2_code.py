"""JobQueue with retry/backoff (delays recorded, never slept)."""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, List, Optional

MAX_ATTEMPTS = 4          # 1 initial attempt + 3 retries
BASE_DELAY = 1.0          # seconds: 1, 2, 4


class JobQueue:
    def __init__(self) -> None:
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._retry_counts: Dict[str, int] = {}
        self._delays: Dict[str, List[float]] = {}
        self._sleeper: Callable[[float], None] = self._noop_sleep

    @staticmethod
    def _noop_sleep(_seconds: float) -> None:
        """Delays are recorded as data, not actually slept."""
        return None

    def set_sleeper(self, sleeper: Optional[Callable[[float], None]]) -> None:
        self._sleeper = sleeper or self._noop_sleep

    def add_job(self, job_id: str, data: Dict[str, Any]) -> None:
        self._jobs[job_id] = dict(data)
        self._retry_counts[job_id] = 0
        self._delays[job_id] = []

    def get_job(self, job_id: str) -> Dict[str, Any]:
        if job_id not in self._jobs:
            raise KeyError(job_id)
        return dict(self._jobs[job_id])

    def retry_count(self, job_id: str) -> int:
        return self._retry_counts.get(job_id, 0)

    def recorded_delays(self, job_id: str) -> List[float]:
        return list(self._delays.get(job_id, []))

    def backoff_delay(self, attempt: int) -> float:
        """Exponential backoff for a failed attempt: 1s, 2s, 4s."""
        return BASE_DELAY * (2 ** attempt)

    def process_job(
        self, job_id: str, processor: Callable[[Dict[str, Any]], Any]
    ) -> bool:
        data = self.get_job(job_id)
        self._retry_counts.setdefault(job_id, 0)
        self._delays.setdefault(job_id, [])

        for attempt in range(MAX_ATTEMPTS):
            try:
                processor(data)
                return True
            except Exception:
                if attempt == MAX_ATTEMPTS - 1:
                    return False
                delay = self.backoff_delay(attempt)
                self._delays[job_id].append(delay)
                self._retry_counts[job_id] += 1
                self._sleeper(delay)

        return False