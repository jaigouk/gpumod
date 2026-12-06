"""Job queue with bounded retries and recorded (never executed) backoff."""

from __future__ import annotations

from typing import Any, Callable, Dict, List

MAX_ATTEMPTS = 4          # 1 initial attempt + 3 retries
BASE_DELAY_SECONDS = 1.0  # backoff sequence: 1.0, 2.0, 4.0


class JobQueue:
    def __init__(self) -> None:
        self._jobs: Dict[str, Any] = {}
        self._retry_count: Dict[str, int] = {}
        self._attempts: Dict[str, int] = {}
        self._delays: Dict[str, List[float]] = {}

    # ------------------------------------------------------------------
    # queue operations
    # ------------------------------------------------------------------
    def add_job(self, job_id: str, data: Any) -> None:
        self._jobs[job_id] = data
        self._retry_count[job_id] = 0
        self._attempts[job_id] = 0
        self._delays[job_id] = []

    def get_job(self, job_id: str) -> Any:
        return self._jobs[job_id]

    def __contains__(self, job_id: str) -> bool:
        return job_id in self._jobs

    def __len__(self) -> int:
        return len(self._jobs)

    def reset_stats(self, job_id: str) -> None:
        self._retry_count[job_id] = 0
        self._attempts[job_id] = 0
        self._delays[job_id] = []

    # ------------------------------------------------------------------
    # retry bookkeeping
    # ------------------------------------------------------------------
    def retry(self, job_id: str) -> int:
        """Number of retries recorded for job_id."""
        return self._retry_count.get(job_id, 0)

    def attempts(self, job_id: str) -> int:
        """Total attempts made for job_id."""
        return self._attempts.get(job_id, 0)

    def delays(self, job_id: str) -> List[float]:
        """Backoff delays that were scheduled for job_id (never slept)."""
        return list(self._delays.get(job_id, ()))

    def _backoff_delay(self, failures: int) -> float:
        return BASE_DELAY_SECONDS * (2 ** (failures - 1))

    # ------------------------------------------------------------------
    # processing
    # ------------------------------------------------------------------
    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self._jobs:
            raise KeyError(f"unknown job_id: {job_id!r}")

        data = self._jobs[job_id]
        failures = 0

        for _ in range(MAX_ATTEMPTS):
            self._attempts[job_id] = self._attempts.get(job_id, 0) + 1
            try:
                processor(data)
            except Exception:
                failures += 1
                if failures < MAX_ATTEMPTS:
                    self._retry_count[job_id] = failures
                    self._delays[job_id].append(self._backoff_delay(failures))
                else:
                    self._retry_count[job_id] = MAX_ATTEMPTS - 1
                    continue
            else:
                return True

        return False