from typing import Any, Callable, Dict, List

__all__ = ["JobQueue"]


class JobQueue:
    """A minimal job queue with retry handling for `process_job`."""

    MAX_ATTEMPTS = 4
    BACKOFF_DELAYS = (1.0, 2.0, 4.0)  # seconds: 1s, 2s, 4s (recorded, never slept)

    def __init__(self) -> None:
        self._jobs: Dict[str, Any] = {}
        self._retry_counts: Dict[str, int] = {}
        self._delays: Dict[str, List[float]] = {}
        self._status: Dict[str, str] = {}

    # ------------------------------------------------------------------ queue

    def add_job(self, job_id: str, data: Any) -> None:
        self._jobs[job_id] = data
        self._retry_counts.setdefault(job_id, 0)
        self._delays.setdefault(job_id, [])
        self._status.setdefault(job_id, "pending")

    def retry_count(self, job_id: str) -> int:
        return self._retry_counts[job_id]

    def recorded_delays(self, job_id: str) -> List[float]:
        return list(self._delays[job_id])

    def status(self, job_id: str) -> str:
        return self._status[job_id]

    # ---------------------------------------------------------------- retry

    def process_job(self, job_id: str, processor: Callable[[Any], Any]) -> bool:
        """Run `processor(data)` with up to 4 attempts (1 initial + 3 retries).

        Delays of 1s, 2s, 4s are recorded as data, never actually slept.
        Returns True on the first successful attempt, False if all attempts fail.
        """
        data = self._jobs[job_id]

        for attempt in range(1, self.MAX_ATTEMPTS + 1):
            try:
                processor(data)
            except Exception:
                if attempt == self.MAX_ATTEMPTS:
                    self._status[job_id] = "failed"
                    return False
                self._delays[job_id].append(self.BACKOFF_DELAYS[attempt - 1])
                self._retry_counts[job_id] = attempt
                self._status[job_id] = "retrying"
            else:
                self._retry_counts[job_id] = attempt - 1
                self._status[job_id] = "succeeded"
                return True

        self._status[job_id] = "failed"
        return False