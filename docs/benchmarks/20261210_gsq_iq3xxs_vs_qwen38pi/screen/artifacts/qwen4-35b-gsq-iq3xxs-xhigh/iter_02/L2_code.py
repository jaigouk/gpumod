"""JobQueue: a minimal job queue with bounded, recorded exponential backoff retries."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Callable, Dict, List, Optional

__all__ = ["JobQueue", "MAX_ATTEMPTS", "BASE_DELAY"]

MAX_ATTEMPTS = 4  # 1 initial attempt + 3 retries
BASE_DELAY = 1.0  # seconds; delays double each retry: 1s, 2s, 4s

Processor = Callable[[Dict[str, Any]], Any]


class JobQueue:
    """Stores jobs by id and processes them with retry/backoff bookkeeping.

    Backoff delays are *recorded as data*, never actually slept.
    """

    def __init__(
        self,
        max_attempts: int = MAX_ATTEMPTS,
        base_delay: float = BASE_DELAY,
        sleeper: Optional[Callable[[float], None]] = None,
    ) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        if base_delay < 0:
            raise ValueError("base_delay must be >= 0")
        self.max_attempts = max_attempts
        self.base_delay = base_delay
        # `sleeper` exists only so callers *could* opt into real sleeping;
        # by default nothing is ever slept.
        self._sleeper = sleeper

        self._data: Dict[str, Dict[str, Any]] = {}
        self._attempts: Dict[str, int] = defaultdict(int)
        self._retry_counts: Dict[str, int] = defaultdict(int)
        self._delays: Dict[str, List[float]] = defaultdict(list)
        self._status: Dict[str, Optional[bool]] = {}

        self.backoff_log: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------ jobs

    def add_job(self, job_id: str, data: Dict[str, Any]) -> None:
        """Register a job. `data` is the dict handed to the processor."""
        if not isinstance(data, dict):
            raise TypeError("data must be a dict")
        self._data[job_id] = data
        self._attempts[job_id] = 0
        self._retry_counts[job_id] = 0
        self._delays[job_id] = []
        self._status[job_id] = None

    def has_job(self, job_id: str) -> bool:
        return job_id in self._data

    def get_data(self, job_id: str) -> Dict[str, Any]:
        self._require(job_id)
        return self._data[job_id]

    def job_ids(self) -> List[str]:
        return list(self._data)

    # -------------------------------------------------------------- retrying

    def process_job(self, job_id: str, processor: Processor) -> bool:
        """Run `processor(data)` with up to 4 attempts and recorded backoff.

        Returns True on the first attempt that does not raise, False if all
        attempts raise. Failures are recorded along with the 1s / 2s / 4s
        delays that *would* have been slept.
        """
        self._require(job_id)
        data = self._data[job_id]

        attempt = 0
        while True:
            attempt += 1
            self._attempts[job_id] = attempt
            self._retry_counts[job_id] = attempt - 1

            try:
                processor(data)
            except Exception:
                if attempt >= self.max_attempts:
                    self._status[job_id] = False
                    return False
                delay = self._backoff_delay(attempt)
                self._delays[job_id].append(delay)
                self.backoff_log.append(
                    {"job_id": job_id, "failed_attempt": attempt, "delay": delay}
                )
                self._sleep(delay)
            else:
                self._status[job_id] = True
                return True

    def _backoff_delay(self, failed_attempt: int) -> float:
        """Exponential backoff: base * 2 ** (failed_attempt - 1) -> 1s, 2s, 4s."""
        return self.base_delay * (2 ** (failed_attempt - 1))

    def _sleep(self, delay: float) -> None:
        # Deliberately a no-op by default: delays are data, not real waits.
        if self._sleeper is not None:
            self._sleeper(delay)

    # ------------------------------------------------------------- introspect

    def attempts_for(self, job_id: str) -> int:
        """Total attempts made for the job (including the first one)."""
        self._require(job_id)
        return self._attempts[job_id]

    def retry_count_for(self, job_id: str) -> int:
        """Number of retries performed for the job (0 if it never failed)."""
        self._require(job_id)
        return self._retry_counts[job_id]

    def delays_for(self, job_id: str) -> List[float]:
        self._require(job_id)
        return list(self._delays[job_id])

    def status_for(self, job_id: str) -> Optional[bool]:
        """True = succeeded, False = exhausted retries, None = not processed."""
        self._require(job_id)
        return self._status[job_id]

    def reset_job(self, job_id: str) -> None:
        self._require(job_id)
        self._attempts[job_id] = 0
        self._retry_counts[job_id] = 0
        self._delays[job_id] = []
        self._status[job_id] = None

    def _require(self, job_id: str) -> None:
        if job_id not in self._data:
            raise KeyError(f"unknown job_id: {job_id!r}")