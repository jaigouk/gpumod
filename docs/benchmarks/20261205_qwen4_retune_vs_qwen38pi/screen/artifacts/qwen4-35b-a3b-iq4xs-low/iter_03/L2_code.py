from typing import Any, Callable, Dict, List


class JobQueue:
    """Simple in-memory job queue with recorded retry/backoff data."""

    MAX_ATTEMPTS = 4  # initial attempt + 3 retries
    BACKOFF_DELAYS = (1.0, 2.0, 4.0)

    def __init__(self) -> None:
        self.jobs: Dict[str, Any] = {}
        self.retry_counts: Dict[str, int] = {}
        self.retry_delays: Dict[str, List[float]] = {}

    def add_job(self, job_id: str, data: Any) -> None:
        self.jobs[job_id] = data
        self.retry_counts.setdefault(job_id, 0)
        self.retry_delays.setdefault(job_id, [])

    def process_job(self, job_id: str, processor: Callable) -> bool:
        data = self.jobs[job_id]
        self.retry_counts.setdefault(job_id, 0)
        delays = self.retry_delays.setdefault(job_id, [])

        for attempt in range(self.MAX_ATTEMPTS):
            try:
                processor(data)
                return True
            except Exception:
                if attempt < self.MAX_ATTEMPTS - 1:
                    self.retry_counts[job_id] += 1
                    delays.append(self.BACKOFF_DELAYS[attempt])
                    # No sleeping: backoff delays are recorded as data only.
        return False