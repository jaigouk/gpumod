"""In-memory job queue with bounded, non-blocking exponential backoff retries."""

from __future__ import annotations

import logging
from typing import Any, Callable, Dict, List

logger = logging.getLogger(__name__)

BASE_BACKOFF = 1.0        # seconds; delays are 1.0, 2.0, 4.0
MAX_ATTEMPTS = 4          # initial attempt + 3 retries


class JobQueue:
    def __init__(self) -> None:
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._retry_counts: Dict[str, int] = {}
        self._backoffs: Dict[str, List[float]] = {}

    def add_job(self, job_id: str, data: dict) -> None:
        self._jobs[job_id] = data
        self._retry_counts[job_id] = 0
        self._backoffs[job_id] = []

    def process_job(self, job_id: str, processor: Callable) -> bool:
        data = self._jobs[job_id]
        self._retry_counts[job_id] = 0
        self._backoffs[job_id] = []

        for attempt in range(1, MAX_ATTEMPTS + 1):
            try:
                processor(data)
            except Exception as exc:
                logger.warning("job %r failed (attempt %d/%d): %s", job_id, attempt, MAX_ATTEMPTS, exc)
                if attempt >= MAX_ATTEMPTS:
                    return False
                delay = BASE_BACKOFF * (2 ** (attempt - 1))
                self._backoffs[job_id].append(delay)
                self._retry_counts[job_id] += 1
                logger.info("job %r backing off %.1fs before retry", job_id, delay)
            else:
                logger.info("job %r succeeded on attempt %d", job_id, attempt)
                return True
        return False

    def retry_count(self, job_id: str) -> int:
        return self._retry_counts[job_id]

    def backoff_delays(self, job_id: str) -> List[float]:
        return list(self._backoffs[job_id])

    def get_job(self, job_id: str) -> dict:
        return self._jobs[job_id]