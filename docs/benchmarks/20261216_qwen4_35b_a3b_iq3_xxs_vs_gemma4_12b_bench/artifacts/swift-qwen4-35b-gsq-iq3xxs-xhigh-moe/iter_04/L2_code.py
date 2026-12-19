import time
from typing import Any, Callable, Dict, List, Tuple


class JobQueue:
    """Queue of jobs with bounded retry + recorded exponential backoff."""

    MAX_ATTEMPTS = 4                      # 1 initial + 3 retries
    BACKOFF_DELAYS: Tuple[float, ...] = (1.0, 2.0, 4.0)

    def __init__(self) -> None:
        self._jobs: Dict[str, Any] = {}
        self.retry_counts: Dict[str, int] = {}
        self.backoff_log: List[Tuple[str, float]] = []

    def add_job(self, job_id: str, data: Any) -> None:
        self._jobs[job_id] = data
        self.retry_counts.setdefault(job_id, 0)

    def get_job(self, job_id: str) -> Any:
        return self._jobs[job_id]

    def process_job(self, job_id: str, processor: Callable) -> bool:
        """
        Run processor(data) for job_id, retrying on any exception.

        Returns True on the first successful attempt, False if all
        MAX_ATTEMPTS attempts raise. Backoff delays are recorded, not slept.
        """
        data = self._jobs[job_id]

        for attempt in range(self.MAX_ATTEMPTS):
            try:
                processor(data)
                return True
            except Exception:
                if attempt == self.MAX_ATTEMPTS - 1:
                    return False
                delay = self.BACKOFF_DELAYS[attempt]
                self.backoff_log.append((job_id, delay))
                self.retry_counts[job_id] = self.retry_counts.get(job_id, 0) + 1

        return False