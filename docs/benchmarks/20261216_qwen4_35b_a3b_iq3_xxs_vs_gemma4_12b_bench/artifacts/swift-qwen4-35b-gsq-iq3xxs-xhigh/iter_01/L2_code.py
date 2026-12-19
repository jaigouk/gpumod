import time
from typing import Any, Callable, Dict, List, Optional, Tuple


class JobQueue:
    """Job queue with retry + recorded exponential backoff (no real sleeping)."""

    MAX_ATTEMPTS = 4  # initial attempt + 3 retries

    def __init__(self) -> None:
        self.jobs: Dict[str, Dict[str, Any]] = {}
        self.retry_counts: Dict[str, int] = {}          # retries performed per job
        self.backoff_delays: Dict[str, List[float]] = {}  # recorded delays per job
        self.sleep_log: List[Tuple[str, float]] = []      # (job_id, delay) never slept

    # ------------------------------------------------------------------
    def add_job(self, job_id: str, data: Dict[str, Any]) -> None:
        self.jobs[job_id] = dict(data)
        self.retry_counts[job_id] = 0
        self.backoff_delays[job_id] = []

    # ------------------------------------------------------------------
    def backoff_for(self, retry_index: int) -> float:
        """1s, 2s, 4s for retry_index 0, 1, 2."""
        return float(2 ** retry_index)

    def _wait(self, job_id: str, delay: float) -> None:
        """Recorded backoff only — deliberately does NOT sleep."""
        self.sleep_log.append((job_id, delay))
        self.backoff_delays[job_id].append(delay)

    # ------------------------------------------------------------------
    def process_job(
        self, job_id: str, processor: Callable[[Dict[str, Any]], Any]
    ) -> bool:
        data = self.jobs[job_id]

        for attempt in range(1, self.MAX_ATTEMPTS + 1):
            try:
                processor(data)
                return True
            except Exception:
                if attempt < self.MAX_ATTEMPTS:
                    self.retry_counts[job_id] = attempt  # retries done so far
                    self._wait(job_id, self.backoff_for(attempt - 1))

        return False

    # ------------------------------------------------------------------
    def last_error: Optional[Exception] = None  # placeholder; set by callers if desired