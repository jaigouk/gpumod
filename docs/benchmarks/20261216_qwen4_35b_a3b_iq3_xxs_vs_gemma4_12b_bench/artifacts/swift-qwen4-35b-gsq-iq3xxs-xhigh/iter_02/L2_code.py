from typing import Any, Callable, Dict, List

MAX_ATTEMPTS = 4


class JobQueue:
    """FIFO-ish job store with retry tracking (no real sleeping)."""

    def __init__(self) -> None:
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._retry_counts: Dict[str, int] = {}
        self._backoff_delays: Dict[str, List[float]] = {}

    def add_job(self, job_id: str, data: Dict[str, Any]) -> None:
        self._jobs[job_id] = dict(data)

    def get_data(self, job_id: str) -> Dict[str, Any]:
        return self._jobs[job_id]

    def retry_count(self, job_id: str) -> int:
        return self._retry_counts.get(job_id, 0)

    def backoff_delays(self, job_id: str) -> List[float]:
        return list(self._backoff_delays.get(job_id, []))

    def process_job(self, job_id: str, processor: Callable) -> bool:
        data = self._jobs[job_id]
        delays = self._backoff_delays.setdefault(job_id, [])
        retries = self._retry_counts.setdefault(job_id, 0)

        for attempt in range(1, MAX_ATTEMPTS + 1):
            try:
                processor(data)
            except Exception:
                if attempt >= MAX_ATTEMPTS:
                    return False
                delays.append(2.0 ** (attempt - 1))
                retries += 1
            else:
                return True

        return False