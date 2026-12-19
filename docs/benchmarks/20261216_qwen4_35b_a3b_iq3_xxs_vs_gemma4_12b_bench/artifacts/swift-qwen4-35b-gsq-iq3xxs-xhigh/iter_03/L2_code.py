from typing import Any, Callable, Dict, List, Optional

MAX_ATTEMPTS = 4
BACKOFF_BASE = 1.0


class JobQueue:
    def __init__(self, max_attempts: int = MAX_ATTEMPTS, backoff_base: float = BACKOFF_BASE):
        self.max_attempts = max_attempts
        self.backoff_base = backoff_base
        self._jobs: Dict[str, dict] = {}
        self._retry_counts: Dict[str, int] = {}
        self._backoff_delays: Dict[str, List[float]] = {}
        self._results: Dict[str, bool] = {}

    def add_job(self, job_id: str, data: dict) -> None:
        self._jobs[job_id] = data
        self._retry_counts.setdefault(job_id, 0)
        self._backoff_delays.setdefault(job_id, [])

    def get_job_data(self, job_id: str) -> dict:
        return self._jobs[job_id]

    def retry_count(self, job_id: str) -> int:
        return self._retry_counts.get(job_id, 0)

    def backoff_delays(self, job_id: str) -> List[float]:
        return list(self._backoff_delays.get(job_id, []))

    def result(self, job_id: str) -> Optional[bool]:
        return self._results.get(job_id)

    def process_job(self, job_id: str, processor: Callable[[dict], Any]) -> bool:
        data = self._jobs[job_id]
        delays: List[float] = []
        retries = 0

        for attempt in range(1, self.max_attempts + 1):
            try:
                processor(data)
            except Exception:
                if attempt == self.max_attempts:
                    break
                delays.append(self.backoff_base * (2 ** (attempt - 1)))
                retries += 1
            else:
                self._retry_counts[job_id] = retries
                self._backoff_delays[job_id] = delays
                self._results[job_id] = True
                return True

        self._retry_counts[job_id] = retries
        self._backoff_delays[job_id] = delays
        self._results[job_id] = False
        return False