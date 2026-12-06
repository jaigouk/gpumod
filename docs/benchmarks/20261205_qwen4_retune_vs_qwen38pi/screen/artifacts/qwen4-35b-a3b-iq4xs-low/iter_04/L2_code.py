from collections import defaultdict
from typing import Any, Callable, Dict, List, Optional


class JobQueue:
    """A simple job queue with retry support."""

    MAX_ATTEMPTS = 4
    BASE_DELAY = 1.0

    def __init__(self) -> None:
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._retry_counts: Dict[str, int] = defaultdict(int)
        self._delays: Dict[str, List[float]] = defaultdict(list)

    def add_job(self, job_id: str, data: Dict[str, Any]) -> None:
        if not isinstance(job_id, str):
            raise TypeError("job_id must be a string")
        if not isinstance(data, dict):
            raise TypeError("data must be a dict")
        self._jobs[job_id] = data
        self._retry_counts[job_id] = 0
        self._delays[job_id] = []

    def has_job(self, job_id: str) -> bool:
        return job_id in self._jobs

    def get_job_data(self, job_id: str) -> Optional[Dict[str, Any]]:
        return self._jobs.get(job_id)

    def retry_count(self, job_id: str) -> int:
        return self._retry_counts.get(job_id, 0)

    def recorded_delays(self, job_id: str) -> List[float]:
        return list(self._delays.get(job_id, []))

    def process_job(self, job_id: str, processor: Callable[[Dict[str, Any]], Any]) -> bool:
        """
        Process a job, retrying up to MAX_ATTEMPTS total attempts.

        Backoff delays are exponential (1s, 2s, 4s) but are never actually
        slept; they are recorded in `recorded_delays(job_id)` instead.

        Returns True if any attempt succeeded, False if all attempts raised.
        """
        if job_id not in self._jobs:
            raise KeyError(f"Unknown job_id: {job_id!r}")
        if not callable(processor):
            raise TypeError("processor must be callable")

        data = self._jobs[job_id]
        attempts = 0

        for attempt in range(1, self.MAX_ATTEMPTS + 1):
            attempts += 1
            try:
                processor(data)
            except Exception:
                self._retry_counts[job_id] = attempts - 1
                if attempt < self.MAX_ATTEMPTS:
                    self._delays[job_id].append(
                        self.BASE_DELAY * (2 ** (attempt - 1))
                    )
                    continue
                return False
            else:
                self._retry_counts[job_id] = attempts - 1
                return True

        return False

    def remove_job(self, job_id: str) -> None:
        self._jobs.pop(job_id, None)
        self._retry_counts.pop(job_id, None)
        self._delays.pop(job_id, None)