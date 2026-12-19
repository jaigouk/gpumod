import time
from typing import Any, Callable, Dict, List, Optional


class JobQueue:
    MAX_ATTEMPTS = 4
    BASE_DELAY = 1.0

    def __init__(self) -> None:
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._retry_counts: Dict[str, int] = {}
        self._backoffs: Dict[str, List[float]] = {}
        self._results: Dict[str, bool] = {}

    def add_job(self, job_id: str, data: Dict[str, Any]) -> None:
        self._jobs[job_id] = data
        self._retry_counts.setdefault(job_id, 0)
        self._backoffs.setdefault(job_id, [])

    def _backoff(self, attempt: int) -> float:
        return self.BASE_DELAY * (2 ** (attempt - 1))

    def _record_delay(self, job_id: str, delay: float) -> None:
        self._backoffs.setdefault(job_id, []).append(delay)

    def process_job(self, job_id: str, processor: Callable[[Dict[str, Any]], Any]) -> bool:
        data = self._jobs[job_id]
        self._retry_counts.setdefault(job_id, 0)

        for attempt in range(1, self.MAX_ATTEMPTS + 1):
            try:
                processor(data)
            except Exception:
                self._retry_counts[job_id] = attempt
                if attempt >= self.MAX_ATTEMPTS:
                    self._results[job_id] = False
                    return False
                delay = self._backoff(attempt)
                self._record_delay(job_id, delay)
            else:
                self._results[job_id] = True
                return True

        self._results[job_id] = False
        return False

    def retry_count(self, job_id: str) -> int:
        return self._retry_counts.get(job_id, 0)

    def backoff_delays(self, job_id: str) -> List[float]:
        return list(self._backoffs.get(job_id, []))

    def result(self, job_id: str) -> Optional[bool]:
        return self._results.get(job_id)