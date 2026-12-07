"""Job queue with retry support (standard library only)."""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

DEFAULT_MAX_ATTEMPTS = 4          # 1 initial attempt + 3 retries
DEFAULT_BASE_DELAY = 1.0          # seconds -> 1s, 2s, 4s


class JobQueue:
    """Stores job payloads and processes them with bounded exponential backoff."""

    def __init__(
        self,
        max_attempts: int = DEFAULT_MAX_ATTEMPTS,
        base_delay: float = DEFAULT_BASE_DELAY,
        sleeper: Optional[Callable[[float], None]] = None,
    ) -> None:
        self.max_attempts = max_attempts
        self.base_delay = base_delay
        # Deliberately no real sleeping by default: delays are recorded as data.
        self._sleeper = sleeper

        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._retry_counts: Dict[str, int] = {}
        self._delays: List[float] = []
        self._job_delays: Dict[str, List[float]] = {}
        self._results: Dict[str, bool] = {}

    # ------------------------------------------------------------------ setup

    def add_job(self, job_id: str, data: Dict[str, Any]) -> None:
        self._jobs[job_id] = data
        self._retry_counts[job_id] = 0
        self._job_delays[job_id] = []
        self._results.pop(job_id, None)

    def get_job(self, job_id: str) -> Dict[str, Any]:
        if job_id not in self._jobs:
            raise KeyError(job_id)
        return self._jobs[job_id]

    # ---------------------------------------------------------------- process

    def process_job(self, job_id: str, processor: Callable[[Dict[str, Any]], Any]) -> bool:
        """Run ``processor`` on the job payload, retrying up to max_attempts times.

        Returns True as soon as one attempt succeeds, False if every attempt raises.
        Failed attempts schedule exponential backoff delays (1s, 2s, 4s ...) which
        are recorded rather than slept, unless a sleeper was injected.
        """
        if job_id not in self._jobs:
            raise KeyError(job_id)

        data = self._jobs[job_id]
        attempts = 0

        while attempts < self.max_attempts:
            attempts += 1
            try:
                processor(data)
            except Exception:
                self._retry_counts[job_id] = attempts - 1
                if attempts < self.max_attempts:
                    delay = self.backoff_delay(attempts)
                    self._delays.append(delay)
                    self._job_delays[job_id].append(delay)
                    if self._sleeper is not None:
                        self._sleeper(delay)
                continue

            self._retry_counts[job_id] = attempts - 1
            self._results[job_id] = True
            return True

        self._retry_counts[job_id] = self.max_attempts - 1
        self._results[job_id] = False
        return False

    # ------------------------------------------------------------------ state

    def backoff_delay(self, attempt: int) -> float:
        """Delay before retrying after ``attempt`` (1-based) failed try."""
        return self.base_delay * (2 ** (attempt - 1))

    def retry_count(self, job_id: str) -> int:
        return self._retry_counts.get(job_id, 0)

    def delays_for_job(self, job_id: str) -> List[float]:
        return list(self._job_delays.get(job_id, []))

    @property
    def recorded_delays(self) -> List[float]:
        return list(self._delays)

    def succeeded(self, job_id: str) -> Optional[bool]:
        return self._results.get(job_id)