from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional


class JobQueue:
    """In-memory job queue with bounded retries and recorded exponential backoff."""

    MAX_ATTEMPTS = 4          # initial attempt + 3 retries
    BACKOFF_BASE = 1.0        # seconds; delays: 1, 2, 4

    def __init__(self) -> None:
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._order: List[str] = []
        self._retry_counts: Dict[str, int] = {}
        self._delays: Dict[str, List[float]] = {}
        self._errors: Dict[str, List[Exception]] = {}
        self._results: Dict[str, bool] = {}

    # ------------------------------------------------------------------ queue

    def add_job(self, job_id: str, data: Dict[str, Any]) -> None:
        if job_id in self._jobs:
            raise KeyError(f"duplicate job_id: {job_id!r}")
        self._jobs[job_id] = dict(data)
        self._order.append(job_id)
        self._retry_counts[job_id] = 0
        self._delays[job_id] = []
        self._errors[job_id] = []
        self._results[job_id] = None  # type: ignore[assignment]

    def has_job(self, job_id: str) -> bool:
        return job_id in self._jobs

    def job_ids(self) -> List[str]:
        return list(self._order)

    # ----------------------------------------------------------------- retry

    def retry_count(self, job_id: str) -> int:
        return self._retry_counts.get(job_id, 0)

    def retry_delays(self, job_id: str) -> List[float]:
        return list(self._delays.get(job_id, []))

    def last_result(self, job_id: str) -> Optional[bool]:
        return self._results.get(job_id)

    # -------------------------------------------------------------- process

    def process_job(self, job_id: str, processor: Callable[[Dict[str, Any]], Any]) -> bool:
        if job_id not in self._jobs:
            raise KeyError(f"unknown job_id: {job_id!r}")

        data = self._jobs[job_id]
        self._retry_counts[job_id] = 0
        self._delays[job_id] = []
        self._errors[job_id] = []

        attempt = 0
        while attempt < self.MAX_ATTEMPTS:
            attempt += 1
            try:
                processor(data)
                self._retry_counts[job_id] = attempt - 1
                self._results[job_id] = True
                return True
            except Exception as exc:
                self._errors[job_id].append(exc)
                if attempt < self.MAX_ATTEMPTS:
                    self._delays[job_id].append(
                        self.BACKOFF_BASE * (2 ** (attempt - 1))
                    )
                    self._retry_counts[job_id] = attempt

        self._retry_counts[job_id] = self.MAX_ATTEMPTS - 1
        self._results[job_id] = False
        return False