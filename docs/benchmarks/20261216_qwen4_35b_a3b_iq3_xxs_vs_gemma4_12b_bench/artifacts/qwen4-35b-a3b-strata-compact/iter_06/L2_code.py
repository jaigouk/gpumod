import time
from collections import defaultdict
from typing import Any, Callable, Dict, List, Optional


class JobQueue:
    """A minimal job queue with retry/backoff tracking.

    Retries are *recorded*, never slept on: the delays that would have been
    used are stored as data so tests can assert on them.
    """

    MAX_ATTEMPTS = 4  # 1 initial attempt + 3 retries
    BASE_DELAY = 1.0  # seconds; backoff is BASE_DELAY * 2 ** n

    def __init__(self) -> None:
        self._jobs: Dict[str, Any] = {}
        self._retry_counts: Dict[str, int] = defaultdict(int)
        self._retry_delays: Dict[str, List[float]] = defaultdict(list)
        self._attempt_counts: Dict[str, int] = defaultdict(int)

    # ------------------------------------------------------------------ jobs

    def add_job(self, job_id: str, data: Any) -> str:
        self._jobs[job_id] = data
        self._attempt_counts[job_id] = 0
        return job_id

    def get_job(self, job_id: str) -> Optional[Any]:
        return self._jobs.get(job_id)

    def remove_job(self, job_id: str) -> bool:
        self._jobs.pop(job_id, None)
        self._retry_counts.pop(job_id, None)
        self._retry_delays.pop(job_id, None)
        self._attempt_counts.pop(job_id, None)
        return True

    def job_ids(self) -> List[str]:
        return list(self._jobs)

    # -------------------------------------------------------------- backoff

    def backoff_delays(self) -> List[float]:
        """The delays that would be waited on: 1s, 2s, 4s."""
        return [self.BASE_DELAY * (2 ** i) for i in range(self.MAX_ATTEMPTS - 1)]

    def retry_delays(self, job_id: str) -> List[float]:
        return list(self._retry_delays.get(job_id, []))

    def retry_count(self, job_id: str) -> int:
        return self._retry_counts.get(job_id, 0)

    def attempt_count(self, job_id: str) -> int:
        return self._attempt_counts.get(job_id, 0)

    # ------------------------------------------------------------- retrying

    def retry(self, job_id: str, processor: Callable[[Any], Any]) -> bool:
        """Alias kept for symmetry with the retry API."""
        return self.process_job(job_id, processor)

    def process_job(self, job_id: str, processor: Callable[[Any], Any]) -> bool:
        data = self._jobs.get(job_id)
        delays = self.backoff_delays()

        for attempt in range(self.MAX_ATTEMPTS):
            self._attempt_counts[job_id] = attempt + 1
            try:
                processor(data)
            except Exception:
                if attempt == self.MAX_ATTEMPTS - 1:
                    # Final attempt failed: no further backoff is scheduled.
                    break
                # Record the backoff we *would* have slept for (no real sleep).
                self._retry_delays[job_id].append(delays[attempt])
                self._retry_counts[job_id] += 1
                continue

            return True

        return False