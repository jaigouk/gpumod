"""Job queue with recorded (non-blocking) exponential-backoff retries."""

from typing import Any, Callable, Dict, List

BASE_DELAY: float = 1.0
MAX_ATTEMPTS: int = 4  # 1 initial attempt + 3 retries


class JobQueue:
    def __init__(self) -> None:
        self.jobs: Dict[str, Dict[str, Any]] = {}
        self.attempts: Dict[str, int] = {}
        self.retry_count: Dict[str, int] = {}
        self.backoff_delays: Dict[str, List[float]] = {}

    def add_job(self, job_id: str, data: Dict[str, Any]) -> None:
        self.jobs[job_id] = data
        self.attempts.setdefault(job_id, 0)
        self.retry_count.setdefault(job_id, 0)
        self.backoff_delays.setdefault(job_id, [])

    def get_job(self, job_id: str) -> Dict[str, Any]:
        return self.jobs[job_id]

    def get_retry_count(self, job_id: str) -> int:
        return self.retry_count.get(job_id, 0)

    def get_backoff_delays(self, job_id: str) -> List[float]:
        return list(self.backoff_delays.get(job_id, []))

    def process_job(self, job_id: str, processor: Callable) -> bool:
        """Run `processor(data)` with up to 4 total attempts.

        Retries use exponential backoff of 1s, 2s, 4s, which are recorded
        as data (never actually slept). Returns True if any attempt succeeds,
        False if all 4 attempts raise.
        """
        data = self.jobs[job_id]
        self.attempts[job_id] = 0
        self.retry_count[job_id] = 0
        self.backoff_delays[job_id] = []

        delays: List[float] = []

        for attempt in range(1, MAX_ATTEMPTS + 1):
            self.attempts[job_id] = attempt
            try:
                processor(data)
            except Exception:
                self.retry_count[job_id] = attempt - 1
                if attempt < MAX_ATTEMPTS:
                    delays.append(BASE_DELAY * (2 ** (attempt - 1)))
                continue

            self.retry_count[job_id] = attempt - 1
            self.backoff_delays[job_id] = delays
            return True

        self.retry_count[job_id] = MAX_ATTEMPTS - 1
        self.backoff_delays[job_id] = delays
        return False