from typing import Callable, Dict, List, Tuple


class JobQueue:
    """FIFO-ish job bag with bounded retries and recorded (never applied) backoff."""

    MAX_ATTEMPTS = 4      # 1 initial attempt + 3 retries
    BACKOFF_BASE = 2.0    # recorded delays: 1s, 2s, 4s

    def __init__(self) -> None:
        self._jobs: Dict[str, dict] = {}
        self._retry_counts: Dict[str, int] = {}
        self._delays: Dict[str, List[float]] = {}

    def add_job(self, job_id: str, data: dict) -> None:
        self._jobs[job_id] = data
        self._retry_counts.setdefault(job_id, 0)
        self._delays.setdefault(job_id, [])

    def retry_count(self, job_id: str) -> int:
        return self._retry_counts.get(job_id, 0)

    def backoff_delays(self, job_id: str) -> Tuple[float, ...]:
        return tuple(self._delays.get(job_id, ()))

    def _backoff_delay(self, attempt_index: int) -> float:
        return self.BACKOFF_BASE ** attempt_index

    def process_job(self, job_id: str, processor: Callable) -> bool:
        data = self._jobs[job_id]
        for attempt in range(self.MAX_ATTEMPTS):
            try:
                processor(data)
                self._retry_counts[job_id] = attempt
                return True
            except Exception:
                if attempt < self.MAX_ATTEMPTS - 1:
                    self._delays[job_id].append(self._backoff_delay(attempt))
        self._retry_counts[job_id] = self.MAX_ATTEMPTS - 1
        return False