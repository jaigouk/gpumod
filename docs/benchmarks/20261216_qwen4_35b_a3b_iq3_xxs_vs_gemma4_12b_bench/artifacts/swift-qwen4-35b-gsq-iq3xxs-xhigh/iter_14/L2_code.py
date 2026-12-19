from typing import Any, Callable, Dict, List


class JobQueue:
    MAX_ATTEMPTS = 4
    BASE_DELAY = 1.0

    def __init__(self) -> None:
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._retry_counts: Dict[str, int] = {}
        self._backoff_delays: Dict[str, List[float]] = {}

    def add_job(self, job_id: str, data: Dict[str, Any]) -> None:
        self._jobs[job_id] = data
        self._retry_counts[job_id] = 0
        self._backoff_delays[job_id] = []

    def get_data(self, job_id: str) -> Dict[str, Any]:
        return self._jobs[job_id]

    def retry_count(self, job_id: str) -> int:
        return self._retry_counts.get(job_id, 0)

    def recorded_delays(self, job_id: str) -> List[float]:
        return list(self._backoff_delays.get(job_id, ()))

    def _backoff_delay(self, attempt: int) -> float:
        return self.BASE_DELAY * (2 ** (attempt - 1))

    def process_job(
        self, job_id: str, processor: Callable[[Dict[str, Any]], Any]
    ) -> bool:
        if job_id not in self._jobs:
            raise KeyError(f"unknown job_id: {job_id!r}")

        data = self._jobs[job_id]
        self._retry_counts.setdefault(job_id, 0)
        delays = self._backoff_delays.setdefault(job_id, [])

        for attempt in range(1, self.MAX_ATTEMPTS + 1):
            try:
                processor(data)
            except Exception:
                if attempt == self.MAX_ATTEMPTS:
                    return False
                delays.append(self._backoff_delay(attempt))
                self._retry_counts[job_id] = attempt
            else:
                return True

        return False