from typing import Any, Callable, Dict, List


class JobQueue:
    MAX_ATTEMPTS = 4          # 1 initial attempt + 3 retries
    BACKOFF_BASE = 1          # seconds; delays are 1, 2, 4

    def __init__(self) -> None:
        self._jobs: Dict[str, dict] = {}
        self._retry_counts: Dict[str, int] = {}
        self._backoff_delays: Dict[str, List[float]] = {}

    def add_job(self, job_id: str, data: dict) -> None:
        self._jobs[job_id] = data
        self._retry_counts.setdefault(job_id, 0)
        self._backoff_delays.setdefault(job_id, [])

    def process_job(self, job_id: str, processor: Callable[[dict], Any]) -> bool:
        data = self._jobs[job_id]
        delays = self._backoff_delays.setdefault(job_id, [])

        for attempt in range(1, self.MAX_ATTEMPTS + 1):
            try:
                processor(data)
            except Exception:
                if attempt < self.MAX_ATTEMPTS:
                    self._retry_counts[job_id] += 1
                    delays.append(self.BACKOFF_BASE ** (attempt - 1))
            else:
                return True

        return False

    def retry_count(self, job_id: str) -> int:
        return self._retry_counts.get(job_id, 0)

    def backoff_delays(self, job_id: str) -> List[float]:
        return list(self._backoff_delays.get(job_id, []))