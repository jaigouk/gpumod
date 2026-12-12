from typing import Any, Callable, Dict, List, Optional


class JobQueue:
    """Simple in-memory job queue with retry support."""

    MAX_ATTEMPTS = 4          # 1 initial attempt + 3 retries
    BASE_DELAY = 1.0          # seconds: 1, 2, 4

    def __init__(self) -> None:
        self._jobs: Dict[str, Any] = {}
        self._retry_counts: Dict[str, int] = {}
        self._backoff_delays: Dict[str, List[float]] = {}
        self._results: Dict[str, bool] = {}

    # --- basic API -------------------------------------------------------

    def add_job(self, job_id: str, data: Any) -> None:
        self._jobs[job_id] = data
        self._retry_counts[job_id] = 0
        self._backoff_delays[job_id] = []
        self._results[job_id] = False

    def get_job(self, job_id: str) -> Optional[Any]:
        return self._jobs.get(job_id)

    def retry_count(self, job_id: str) -> int:
        return self._retry_counts.get(job_id, 0)

    def backoff_delays(self, job_id: str) -> List[float]:
        return list(self._backoff_delays.get(job_id, []))

    def result(self, job_id: str) -> Optional[bool]:
        return self._results.get(job_id)

    # --- retry-aware processing ------------------------------------------

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self._jobs:
            raise KeyError("unknown job_id: %r" % (job_id,))
        data = self._jobs[job_id]

        self._retry_counts[job_id] = 0
        self._backoff_delays[job_id] = []

        for attempt in range(self.MAX_ATTEMPTS):
            try:
                processor(data)
            except Exception:
                if attempt < self.MAX_ATTEMPTS - 1:
                    delay = self.BASE_DELAY * (2 ** attempt)   # 1.0, 2.0, 4.0
                    self._backoff_delays[job_id].append(delay)
                    self._retry_counts[job_id] = attempt + 1
                continue
            self._results[job_id] = True
            return True

        self._results[job_id] = False
        return False