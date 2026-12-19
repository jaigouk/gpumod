from __future__ import annotations

import time
from typing import Any, Callable, Dict, List

MAX_ATTEMPTS = 4
BACKOFF_DELAYS = (1, 2, 4)


class JobQueue:
    def __init__(self, sleep: Callable[[float], Any] = time.sleep) -> None:
        self._jobs: Dict[str, dict] = {}
        self._retry_count: Dict[str, int] = {}
        self._delays: Dict[str, List[float]] = {}
        self._sleep = sleep

    def add_job(self, job_id: str, data: dict) -> None:
        self._jobs[job_id] = data
        self._retry_count[job_id] = 0
        self._delays[job_id] = []

    def process_job(self, job_id: str, processor: Callable[[dict], Any]) -> bool:
        data = self._jobs[job_id]
        for attempt in range(MAX_ATTEMPTS):
            try:
                processor(data)
                return True
            except Exception:
                self._retry_count[job_id] += 1
                if attempt < MAX_ATTEMPTS - 1:
                    self._delays[job_id].append(BACKOFF_DELAYS[attempt])
        return False

    def retries(self, job_id: str) -> int:
        return self._retry_count[job_id]

    def delays(self, job_id: str) -> List[float]:
        return list(self._delays[job_id])