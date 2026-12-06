from typing import Any, Callable, Dict, List, Optional


class JobQueue:
    """In-memory job queue with recorded (non-blocking) retry backoff."""

    MAX_ATTEMPTS = 4                      # initial attempt + 3 retries
    BACKOFF_DELAYS = (1.0, 2.0, 4.0)     # seconds, recorded only

    def __init__(self) -> None:
        self._jobs: Dict[str, dict] = {}
        self._retry_counts: Dict[str, int] = {}
        self._attempts: Dict[str, int] = {}
        self._delays: Dict[str, List[float]] = {}
        self._status: Dict[str, str] = {}

    # ------------------------------------------------------------------ jobs

    def add_job(self, job_id: str, data: dict) -> None:
        self._jobs[job_id] = data
        self._retry_counts[job_id] = 0
        self._attempts[job_id] = 0
        self._delays[job_id] = []
        self._status[job_id] = "queued"

    def get_data(self, job_id: str) -> dict:
        return self._jobs[job_id]

    # -------------------------------------------------------------- metrics

    def get_retry_count(self, job_id: str) -> int:
        return self._retry_counts.get(job_id, 0)

    def get_attempts(self, job_id: str) -> int:
        return self._attempts.get(job_id, 0)

    def get_delays(self, job_id: str) -> List[float]:
        return list(self._delays.get(job_id, []))

    def get_status(self, job_id: str) -> str:
        return self._status.get(job_id, "unknown")

    # ------------------------------------------------------------- processing

    def process_job(self, job_id: str, processor: Callable) -> bool:
        """Run `processor(data)` with retries.

        Up to MAX_ATTEMPTS total attempts. Exponential backoff delays
        (1s, 2s, 4s) are recorded, never slept. Returns True on the first
        successful attempt, False if every attempt raised.
        """
        if job_id not in self._jobs:
            raise KeyError(f"unknown job_id: {job_id!r}")

        data = self._jobs[job_id]

        attempts = 0
        retries = 0
        delays: List[float] = []

        while attempts < self.MAX_ATTEMPTS:
            attempts += 1
            try:
                processor(data)
            except Exception:
                if attempts < self.MAX_ATTEMPTS:
                    delays.append(self.BACKOFF_DELAYS[retries])
                    retries += 1
                continue

            self._attempts[job_id] = attempts
            self._retry_counts[job_id] = retries
            self._delays[job_id] = delays
            self._status[job_id] = "succeeded"
            return True

        self._attempts[job_id] = attempts
        self._retry_counts[job_id] = retries
        self._delays[job_id] = delays
        self._status[job_id] = "failed"
        return False