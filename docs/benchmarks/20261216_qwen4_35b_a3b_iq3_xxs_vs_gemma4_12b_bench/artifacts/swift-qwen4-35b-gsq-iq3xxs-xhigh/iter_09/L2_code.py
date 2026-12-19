from typing import Any, Callable, Dict, List


class JobQueue:
    """Minimal job queue with bounded exponential-backoff retries."""

    MAX_ATTEMPTS = 4          # initial attempt + 3 retries
    BASE_DELAY = 1.0          # seconds, unit for backoff math

    def __init__(self) -> None:
        self.jobs: Dict[str, dict] = {}
        self.retry_counts: Dict[str, int] = {}
        self.backoff_delays: Dict[str, List[float]] = {}
        self.attempts: Dict[str, int] = {}

    def add_job(self, job_id: str, data: dict) -> None:
        self.jobs[job_id] = data
        self.retry_counts.setdefault(job_id, 0)
        self.backoff_delays.setdefault(job_id, [])
        self.attempts.setdefault(job_id, 0)

    def backoff_delay(self, retry_index: int) -> float:
        """Delay in seconds that *would* be slept before retry number retry_index."""
        return self.BASE_DELAY * (2 ** retry_index)

    def retry_count(self, job_id: str) -> int:
        return self.retry_counts.get(job_id, 0)

    def delays(self, job_id: str) -> List[float]:
        return self.backoff_delays.setdefault(job_id, [])

    def process_job(self, job_id: str, processor: Callable[[dict], Any]) -> bool:
        data = self.jobs[job_id]
        delays = self.backoff_delays.setdefault(job_id, [])

        for attempt_index in range(self.MAX_ATTEMPTS):
            self.attempts[job_id] = self.attempts.get(job_id, 0) + 1
            try:
                processor(data)
                return True
            except Exception:
                if attempt_index == self.MAX_ATTEMPTS - 1:
                    return False
                delays.append(self.backoff_delay(attempt_index))
                self.retry_counts[job_id] = self.retry_counts.get(job_id, 0) + 1

        return False