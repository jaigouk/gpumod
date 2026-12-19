"""Job queue with recorded exponential-backoff retries (stdlib only)."""

from __future__ import annotations

from typing import Any, Callable, Dict, List


class JobQueue:
    MAX_ATTEMPTS = 4          # initial attempt + 3 retries
    BACKOFF_BASE = 1.0        # delays: 1.0s, 2.0s, 4.0s

    def __init__(self) -> None:
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._attempts: Dict[str, int] = {}
        self._delays: Dict[str, List[float]] = {}
        self._succeeded: Dict[str, bool] = {}

    # ------------------------------------------------------------------ jobs

    def add_job(self, job_id: str, data: Dict[str, Any]) -> None:
        self._jobs[job_id] = dict(data)
        self._attempts[job_id] = 0
        self._delays[job_id] = []
        self._succeeded[job_id] = False

    # ------------------------------------------------------- retry bookkeeping

    def retry_count(self, job_id: str) -> int:
        """Total attempts made for this job."""
        return self._attempts.get(job_id, 0)

    def backoff_delays(self, job_id: str) -> List[float]:
        """Scheduled (never executed) backoff delays in seconds."""
        return list(self._delays.get(job_id, []))

    def succeeded(self, job_id: str) -> bool:
        return self._succeeded.get(job_id, False)

    # ------------------------------------------------------------- processing

    def process_job(self, job_id: str, processor: Callable[[Dict[str, Any]], Any]) -> bool:
        data = self._jobs[job_id]
        self._attempts[job_id] = 0
        self._delays[job_id] = []

        for attempt in range(1, self.MAX_ATTEMPTS + 1):
            self._attempts[job_id] = attempt
            try:
                processor(data)
            except Exception:
                if attempt == self.MAX_ATTEMPTS:
                    self._succeeded[job_id] = False
                    return False
                # exponential backoff, recorded instead of slept
                self._delays[job_id].append(self.BACKOFF_BASE * (2 ** (attempt - 1)))
                continue
            self._succeeded[job_id] = True
            return True

        return False