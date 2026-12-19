from typing import Any, Callable, Dict, List


class JobQueue:
    MAX_ATTEMPTS = 4          # initial attempt + 3 retries
    BASE_DELAY = 1.0          # exponential backoff base (seconds)

    def __init__(self) -> None:
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._retry_counts: Dict[str, int] = {}
        self._delays: Dict[str, List[float]] = {}

    def add_job(self, job_id: str, data: Dict[str, Any]) -> None:
        self._jobs[job_id] = data
        self._retry_counts[job_id] = 0
        self._delays[job_id] = []

    def _backoff(self, attempt: int) -> float:
        # attempt 0 -> 1s, 1 -> 2s, 2 -> 4s
        return self.BASE_DELAY * (2 ** attempt)

    def retry_count(self, job_id: str) -> int:
        return self._retry_counts.get(job_id, 0)

    def delays(self, job_id: str) -> List[float]:
        return list(self._delays.get(job_id, []))

    def process_job(self, job_id: str, processor: Callable[[Dict[str, Any]], Any]) -> bool:
        data = self._jobs[job_id]
        delays: List[float] = []

        for attempt in range(self.MAX_ATTEMPTS):
            try:
                processor(data)
            except Exception:
                self._retry_counts[job_id] = attempt + 1
                if attempt < self.MAX_ATTEMPTS - 1:
                    delay = self._backoff(attempt)
                    delays.append(delay)
                continue
            self._retry_counts[job_id] = attempt
            self._delays[job_id] = delays
            return True

        self._retry_counts[job_id] = self.MAX_ATTEMPTS - 1
        self._delays[job_id] = delays
        return False