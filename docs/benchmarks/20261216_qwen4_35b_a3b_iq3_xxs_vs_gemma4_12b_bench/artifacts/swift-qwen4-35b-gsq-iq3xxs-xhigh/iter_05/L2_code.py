import time
from typing import Any, Callable, Dict, List, Optional


class JobQueue:
    MAX_ATTEMPTS = 4
    BASE_DELAY = 1.0

    def __init__(self, sleep: Callable[[float], None] = time.sleep) -> None:
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._retries: Dict[str, int] = {}
        self._backoffs: Dict[str, List[float]] = {}
        self._sleep = sleep

    def add_job(self, job_id: str, data: Dict[str, Any]) -> None:
        self._jobs[job_id] = dict(data)
        self._retries[job_id] = 0
        self._backoffs[job_id] = []

    def retry_count(self, job_id: str) -> int:
        return self._retries.get(job_id, 0)

    def backoff_delays(self, job_id: str) -> List[float]:
        return list(self._backoffs.get(job_id, []))

    def _delay_for(self, attempt: int) -> float:
        """Exponential backoff: attempt 1 -> 1s, 2 -> 2s, 3 -> 4s."""
        return self.BASE_DELAY * (2 ** (attempt - 1))

    def process_job(self, job_id: str, processor: Callable[[Dict[str, Any]], Any]) -> bool:
        if job_id not in self._jobs:
            raise KeyError(job_id)

        data = self._jobs[job_id]
        self._retries[job_id] = 0
        delays = self._backoffs[job_id]
        delays.clear()

        for attempt in range(1, self.MAX_ATTEMPTS + 1):
            try:
                processor(data)
                return True
            except Exception:
                if attempt < self.MAX_ATTEMPTS:
                    delay = self._delay_for(attempt)
                    delays.append(delay)
                    self._retries[job_id] = attempt
                    self._sleep(delay)

        return False