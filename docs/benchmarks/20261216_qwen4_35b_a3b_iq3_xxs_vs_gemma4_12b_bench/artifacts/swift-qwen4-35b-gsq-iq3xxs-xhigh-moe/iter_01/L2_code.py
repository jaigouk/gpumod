"""Job queue with retry bookkeeping (no real sleeping)."""

from typing import Callable, Dict, List, Optional

MAX_ATTEMPTS = 4
BASE_DELAY = 1.0


class JobQueue:
    def __init__(
        self,
        attempts: int = MAX_ATTEMPTS,
        base_delay: float = BASE_DELAY,
        sleeper: Optional[Callable[[float], object]] = None,
    ) -> None:
        self.attempts = attempts
        self.base_delay = base_delay
        self._sleeper = sleeper
        self._jobs: Dict[str, dict] = {}
        self._retry_counts: Dict[str, int] = {}
        self._delays: Dict[str, List[float]] = {}
        self._results: Dict[str, bool] = {}

    def add_job(self, job_id: str, data: dict) -> None:
        self._jobs[job_id] = dict(data)
        self._retry_counts[job_id] = 0
        self._delays[job_id] = []
        self._results[job_id] = None

    def retry_count(self, job_id: str) -> int:
        return self._retry_counts[job_id]

    def delays(self, job_id: str) -> List[float]:
        return list(self._delays[job_id])

    def result(self, job_id: str) -> Optional[bool]:
        return self._results[job_id]

    def process_job(self, job_id: str, processor: Callable) -> bool:
        data = self._jobs[job_id]
        for attempt in range(self.attempts):
            try:
                processor(data)
            except Exception:
                if attempt == self.attempts - 1:
                    self._results[job_id] = False
                    return False
                self._retry_counts[job_id] += 1
                delay = self.base_delay * (2 ** attempt)
                self._delays[job_id].append(delay)
                if self._sleeper is not None:
                    self._sleeper(delay)
            else:
                self._results[job_id] = True
                return True
        self._results[job_id] = False
        return False