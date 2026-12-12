"""Job queue with bounded, recorded exponential-backoff retries."""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Tuple


class JobQueue:
    """In-memory queue where each job stores a dict payload."""

    MAX_ATTEMPTS = 4                     # 1 initial attempt + 3 retries
    BACKOFF_SCHEDULE: Tuple[float, ...] = (1.0, 2.0, 4.0)  # delays after attempts 1, 2, 3

    def __init__(self) -> None:
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._attempt_counts: Dict[str, int] = {}
        self._retry_counts: Dict[str, int] = {}
        self._delays: List[Tuple[str, float]] = []

    # ------------------------------------------------------------------ #
    # Queue management
    # ------------------------------------------------------------------ #
    def add_job(self, job_id: str, data: Dict[str, Any]) -> None:
        self._jobs[job_id] = dict(data)
        self._attempt_counts[job_id] = 0
        self._retry_counts[job_id] = 0

    def get_data(self, job_id: str) -> Dict[str, Any]:
        return dict(self._jobs[job_id])

    # ------------------------------------------------------------------ #
    # Retry bookkeeping (recorded, never slept on)
    # ------------------------------------------------------------------ #
    def attempt_count(self, job_id: str) -> int:
        return self._attempt_counts.get(job_id, 0)

    def retry_count(self, job_id: str) -> int:
        return self._retry_counts.get(job_id, 0)

    def recorded_delays(self) -> List[Tuple[str, float]]:
        """All (job_id, delay) backoff waits that *would* have been slept."""
        return list(self._delays)

    # ------------------------------------------------------------------ #
    # Processing
    # ------------------------------------------------------------------ #
    def process_job(self, job_id: str, processor: Callable[[Dict[str, Any]], Any]) -> bool:
        if job_id not in self._jobs:
            raise KeyError(f"unknown job_id: {job_id!r}")

        data = self._jobs[job_id]
        self._attempt_counts.setdefault(job_id, 0)
        self._retry_counts.setdefault(job_id, 0)

        for attempt in range(1, self.MAX_ATTEMPTS + 1):
            self._attempt_counts[job_id] = attempt
            try:
                processor(data)
            except Exception:
                if attempt == self.MAX_ATTEMPTS:
                    return False
                delay = self.BACKOFF_SCHEDULE[attempt - 1]
                self._retry_counts[job_id] += 1
                self._delays.append((job_id, delay))
            else:
                return True

        return False