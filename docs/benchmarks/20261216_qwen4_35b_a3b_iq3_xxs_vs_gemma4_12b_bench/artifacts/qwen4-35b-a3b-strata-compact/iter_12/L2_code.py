"""A minimal standard-library job queue with retry / exponential-backoff support."""

import time
from typing import Any, Callable, Dict, List, Optional


class JobQueue:
    """Queue of jobs keyed by id, with recorded (never executed) retry backoff.

    Delays are recorded as data only: :pyattr:`SLEEP` is ``False``, so no
    wall-clock time is ever consumed.
    """

    MAX_ATTEMPTS = 4          # initial attempt + 3 retries
    BASE_DELAY = 1.0          # seconds
    MAX_DELAY = 4.0           # 1s, 2s, 4s
    SLEEP = False             # record delays instead of sleeping

    def __init__(self) -> None:
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._retry_counts: Dict[str, int] = {}
        self._backoff_log: Dict[str, List[float]] = {}
        self._attempts_log: Dict[str, List[int]] = {}
        self._status: Dict[str, Optional[bool]] = {}

    # ------------------------------------------------------------------ jobs

    def add_job(self, job_id: str, data: dict) -> None:
        """Store a job payload under ``job_id``."""
        if not isinstance(job_id, str):
            raise TypeError("job_id must be a str")
        if not isinstance(data, dict):
            raise TypeError("data must be a dict")
        self._jobs[job_id] = data
        self._retry_counts[job_id] = 0
        self._backoff_log[job_id] = []
        self._attempts_log[job_id] = []
        self._status[job_id] = None

    def get_job(self, job_id: str) -> Dict[str, Any]:
        """Return the payload stored for ``job_id``."""
        if job_id not in self._jobs:
            raise KeyError(f"Unknown job id: {job_id!r}")
        return self._jobs[job_id]

    def remove_job(self, job_id: str) -> None:
        self._jobs.pop(job_id, None)
        self._retry_counts.pop(job_id, None)
        self._backoff_log.pop(job_id, None)
        self._attempts_log.pop(job_id, None)
        self._status.pop(job_id, None)

    def job_ids(self) -> List[str]:
        return list(self._jobs)

    # -------------------------------------------------------- retry reporting

    def retry_count(self, job_id: str) -> int:
        """Number of retries recorded for the last processing of ``job_id``."""
        return self._retry_counts.get(job_id, 0)

    def backoff_delays(self, job_id: str) -> List[float]:
        """Delays (in seconds) that *would* have been slept, in order."""
        return list(self._backoff_log.get(job_id, []))

    def attempts(self, job_id: str) -> List[int]:
        """1-based attempt numbers that were made for ``job_id``."""
        return list(self._attempts_log.get(job_id, []))

    def succeeded(self, job_id: str) -> Optional[bool]:
        return self._status.get(job_id)

    def _backoff_delay(self, retry_index: int) -> float:
        """Exponential backoff: 1s, 2s, 4s (capped at ``MAX_DELAY``)."""
        return min(self.BASE_DELAY * (2 ** retry_index), self.MAX_DELAY)

    def _record_backoff(self, job_id: str, retry_index: int) -> float:
        delay = self._backoff_delay(retry_index)
        self._backoff_log.setdefault(job_id, []).append(delay)
        self._retry_counts[job_id] = retry_index + 1
        if self.SLEEP:
            time.sleep(delay)          # never used by default
        return delay

    # -------------------------------------------------------------- retrying

    def retry(self, job_id: str, processor: Callable[[dict], Any]) -> bool:
        """Run ``processor`` for ``job_id``, retrying failures with backoff.

        Alias for :meth:`process_job` kept for API compatibility.
        """
        return self.process_job(job_id, processor)

    def process_job(self, job_id: str, processor: Callable[[dict], Any]) -> bool:
        """Process ``job_id`` with up to ``MAX_ATTEMPTS`` total attempts.

        * Calls ``processor(data)`` with the dict given to :meth:`add_job`.
        * On any exception, retries with exponential backoff (1s, 2s, 4s),
          recording the delays as data rather than sleeping.
        * Returns ``True`` on the first successful attempt, ``False`` if every
          attempt raised.
        """
        data = self.get_job(job_id)  # raises KeyError for unknown ids
        if not callable(processor):
            raise TypeError("processor must be callable")

        # Fresh bookkeeping for this processing run.
        self._retry_counts[job_id] = 0
        self._backoff_log[job_id] = []
        self._attempts_log[job_id] = []

        for attempt in range(1, self.MAX_ATTEMPTS + 1):
            self._attempts_log[job_id].append(attempt)
            try:
                processor(data)
            except Exception:
                if attempt == self.MAX_ATTEMPTS:
                    break  # all attempts exhausted
                self._record_backoff(job_id, attempt - 1)
                continue
            else:
                self._status[job_id] = True
                return True

        self._status[job_id] = False
        return False