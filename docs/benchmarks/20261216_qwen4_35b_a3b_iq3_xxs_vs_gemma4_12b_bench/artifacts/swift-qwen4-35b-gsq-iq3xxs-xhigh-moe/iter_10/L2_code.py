from typing import Any, Callable, Dict, List


class JobQueue:
    """Simple FIFO-ish job queue with retry/backoff tracking (no real sleeping)."""

    BASE_DELAY: float = 1.0

    def __init__(self, max_attempts: int = 4, base_delay: float = 1.0) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._order: List[str] = []
        self._retry_counts: Dict[str, int] = {}
        self._delays: Dict[str, List[float]] = {}
        self._last_result: Dict[str, bool] = {}
        self.max_attempts = max_attempts
        self.base_delay = base_delay

    # -- queue -------------------------------------------------------------

    def add_job(self, job_id: str, data: Dict[str, Any]) -> None:
        if job_id in self._jobs:
            raise KeyError(f"duplicate job_id: {job_id}")
        self._jobs[job_id] = dict(data)
        self._order.append(job_id)
        self._retry_counts[job_id] = 0
        self._delays[job_id] = []

    def get_job(self, job_id: str) -> Dict[str, Any]:
        if job_id not in self._jobs:
            raise KeyError(job_id)
        return self._jobs[job_id]

    def __len__(self) -> int:
        return len(self._order)

    # -- retry bookkeeping -------------------------------------------------

    def retry_count(self, job_id: str) -> int:
        return self._retry_counts.get(job_id, 0)

    def delays(self, job_id: str) -> List[float]:
        return list(self._delays.get(job_id, []))

    def backoff_delay(self, retry_index: int) -> float:
        """retry_index 0 -> 1.0, 1 -> 2.0, 2 -> 4.0"""
        return self.base_delay * (2 ** retry_index)

    # -- processing --------------------------------------------------------

    def process_job(self, job_id: str, processor: Callable[[Dict[str, Any]], Any]) -> bool:
        """
        Run `processor(data)`, retrying on any exception.

        Up to `max_attempts` total attempts (1 initial + 3 retries).
        Backoff delays (1s, 2s, 4s) are recorded, never slept.
        Returns True on the first success, False if every attempt raises.
        """
        data = self.get_job(job_id)

        for attempt in range(self.max_attempts):
            try:
                processor(data)
                self._last_result[job_id] = True
                return True
            except Exception:
                if attempt == self.max_attempts - 1:
                    self._last_result[job_id] = False
                    return False
                self._retry_counts[job_id] += 1
                self._delays[job_id].append(self.backoff_delay(attempt))
                # no time.sleep here by design

        self._last_result[job_id] = False
        return False