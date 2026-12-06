import time
from typing import Any, Callable, Dict, List, Optional


class JobQueue:
    def __init__(self) -> None:
        self._jobs: Dict[str, Any] = {}
        self._retry_counts: Dict[str, int] = {}
        self._delays: Dict[str, List[float]] = {}

    def add_job(self, job_id: str, data: Any) -> None:
        self._jobs[job_id] = data
        self._retry_counts.setdefault(job_id, 0)
        self._delays.setdefault(job_id, [])

    def get_job(self, job_id: str) -> Any:
        return self._jobs[job_id]

    def retry_count(self, job_id: str) -> int:
        return self._retry_counts.get(job_id, 0)

    def recorded_delays(self, job_id: str) -> List[float]:
        return list(self._delays.get(job_id, []))

    def process_job(self, job_id: str, processor: Callable[[Any], Any],
                    max_attempts: int = 4, base_delay: float = 1.0,
                    sleeper: Callable[[float], None] = time.sleep) -> bool:
        """
        Process the job's data with `processor`.

        Retries up to `max_attempts` total attempts (initial + 3 retries).
        Exponential backoff delays (1s, 2s, 4s) are recorded, not slept,
        unless an explicit sleeper is supplied.
        """
        if job_id not in self._jobs:
            raise KeyError(job_id)

        data = self._jobs[job_id]
        self._retry_counts.setdefault(job_id, 0)
        self._delays.setdefault(job_id, [])

        for attempt in range(max_attempts):
            try:
                processor(data)
            except Exception:
                retries = attempt + 1
                self._retry_counts[job_id] = retries
                if attempt < max_attempts - 1:
                    delay = base_delay * (2 ** attempt)
                    self._delays[job_id].append(delay)
                    sleeper(delay)
                continue
            return True

        return False