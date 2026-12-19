from __future__ import annotations

import logging
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger(__name__)

MAX_ATTEMPTS = 4
BACKOFF_DELAYS = (1.0, 2.0, 4.0)


class JobQueue:
    """In-memory job queue with bounded, non-blocking retry support."""

    def __init__(self) -> None:
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._order: List[str] = []
        self._retry_counts: Dict[str, int] = {}
        self._retry_delays: Dict[str, List[float]] = {}

    def add_job(self, job_id: str, data: Dict[str, Any]) -> None:
        if job_id in self._jobs:
            raise ValueError(f"job already exists: {job_id!r}")
        self._jobs[job_id] = data
        self._order.append(job_id)
        self._retry_counts[job_id] = 0
        self._retry_delays[job_id] = []

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        return self._jobs.get(job_id)

    def remove_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        job = self._jobs.pop(job_id, None)
        if job is not None and job_id in self._order:
            self._order.remove(job_id)
        self._retry_counts.pop(job_id, None)
        self._retry_delays.pop(job_id, None)
        return job

    def get_retry_count(self, job_id: str) -> int:
        return self._retry_counts.get(job_id, 0)

    def get_retry_delays(self, job_id: str) -> List[float]:
        return list(self._retry_delays.get(job_id, []))

    def process_job(self, job_id: str, processor: Callable[[Dict[str, Any]], Any]) -> bool:
        data = self._jobs.get(job_id)
        if data is None:
            raise KeyError(f"unknown job: {job_id!r}")

        delays: List[float] = []
        attempts = 0

        for attempt in range(1, MAX_ATTEMPTS + 1):
            attempts = attempt
            try:
                processor(data)
                self._retry_counts[job_id] = attempts - 1
                self._retry_delays[job_id] = delays
                return True
            except Exception as exc:
                if attempt >= MAX_ATTEMPTS:
                    logger.error("job %s failed permanently: %s", job_id, exc)
                    break
                delay = BACKOFF_DELAYS[attempt - 1]
                delays.append(delay)
                logger.warning(
                    "job %s attempt %d failed (%s); backoff %.1fs", job_id, attempt, exc, delay
                )

        self._retry_counts[job_id] = attempts
        self._retry_delays[job_id] = delays
        return False