from typing import Any, Callable, Dict, List, Tuple


class JobQueue:
    MAX_ATTEMPTS = 4
    BASE_DELAY = 1

    def __init__(self) -> None:
        self._jobs: Dict[str, dict] = {}
        self._attempts: Dict[str, int] = {}
        self._retry_counts: Dict[str, int] = {}
        self._delays: Dict[str, List[float]] = {}

    def add_job(self, job_id: str, data: dict) -> None:
        self._jobs[job_id] = data
        self._attempts[job_id] = 0
        self._retry_counts[job_id] = 0
        self._delays[job_id] = []

    def _backoff(self, attempt: int) -> float:
        """Exponential backoff: 1s, 2s, 4s ... (never actually slept)."""
        return float(self.BASE_DELAY * (2 ** (attempt - 1)))

    def attempts(self, job_id: str) -> int:
        return self._attempts.get(job_id, 0)

    def retry_count(self, job_id: str) -> int:
        return self._retry_counts.get(job_id, 0)

    def recorded_delays(self, job_id: str) -> List[float]:
        return list(self._delays.get(job_id, []))

    def process_job(self, job_id: str, processor: Callable[[dict], Any]) -> bool:
        if job_id not in self._jobs:
            raise KeyError(f"unknown job_id: {job_id!r}")

        data = self._jobs[job_id]
        self._attempts[job_id] = 0
        self._retry_counts[job_id] = 0
        self._delays[job_id] = []

        for attempt in range(1, self.MAX_ATTEMPTS + 1):
            self._attempts[job_id] = attempt
            try:
                processor(data)
            except Exception:
                self._retry_counts[job_id] += 1
                if attempt < self.MAX_ATTEMPTS:
                    self._delays[job_id].append(self._backoff(attempt))
            else:
                return True

        return False