"""Job queue with bounded, backoff-tracked retries (standard library only)."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

__all__ = ["Job", "JobNotFoundError", "JobQueue"]

MAX_ATTEMPTS = 4
BACKOFF_BASE = 1.0


class JobNotFoundError(KeyError):
    """Raised when a job_id has not been registered with the queue."""


@dataclass
class Job:
    job_id: str
    data: Any
    attempts: int = 0
    retries: int = 0
    backoff_delays: List[float] = field(default_factory=list)
    last_error: Optional[BaseException] = None
    result: Any = None
    succeeded: bool = False


class JobQueue:
    """
    A minimal job queue.

    process_job(job_id, processor) runs processor(data) for the stored payload,
    retrying up to `max_attempts` times in total (1 initial attempt + retries).

    Backoff is exponential (1s, 2s, 4s for the default base) but is never
    actually slept on by default; the delays are recorded on the Job as data.
    """

    def __init__(
        self,
        max_attempts: int = MAX_ATTEMPTS,
        backoff_base: float = BACKOFF_BASE,
        sleeper: Optional[Callable[[float], None]] = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.max_attempts = max(1, int(max_attempts))
        self.backoff_base = float(backoff_base)
        self._jobs: Dict[str, Job] = {}
        self._sleeper = sleeper  # None => record only, never block
        self._clock = clock

    # ------------------------------------------------------------------
    # Registration
    # ------------------------------------------------------------------

    def add_job(self, job_id: str, data: Any) -> Job:
        job = Job(job_id=job_id, data=data)
        self._jobs[job_id] = job
        return job

    def get_job(self, job_id: str) -> Job:
        try:
            return self._jobs[job_id]
        except KeyError:
            raise JobNotFoundError(job_id) from None

    def job_ids(self) -> List[str]:
        return list(self._jobs)

    # ------------------------------------------------------------------
    # Backoff policy (pure computation -- no sleeping)
    # ------------------------------------------------------------------

    def backoff_for(self, retry_index: int) -> float:
        """Delay preceding the attempt after `retry_index` failed retries."""
        return self.backoff_base * (2 ** retry_index)

    def planned_delays(self, max_attempts: Optional[int] = None) -> List[float]:
        attempts = self.max_attempts if max_attempts is None else max_attempts
        return [self.backoff_for(i) for i in range(min(attempts - 1, self.max_attempts - 1))]

    def _wait(self, delay: float) -> None:
        if self._sleeper is not None:
            self._sleeper(delay)

    # ------------------------------------------------------------------
    # Processing / retrying
    # ------------------------------------------------------------------

    def process_job(self, job_id: str, processor: Callable[[Any], Any]) -> bool:
        job = self.get_job(job_id)

        job.attempts = 0
        job.retries = 0
        job.backoff_delays = []
        job.last_error = None
        job.result = None
        job.succeeded = False

        started = self._clock()

        for attempt in range(1, self.max_attempts + 1):
            job.attempts = attempt
            try:
                job.result = processor(job.data)
            except Exception as exc:  # noqa: BLE001 - retries on any processor failure
                job.last_error = exc
                if attempt >= self.max_attempts:
                    break

                delay = self.backoff_for(job.retries)
                job.retries += 1
                job.backoff_delays.append(delay)
                self._wait(delay)
                continue

            job.succeeded = True
            return True

        return False

    def retry(self, job_id: str, processor: Callable[[Any], Any]) -> bool:
        """Alias for process_job."""
        return self.process_job(job_id, processor)

    # ------------------------------------------------------------------
    # Reporting
    # ------------------------------------------------------------------

    def retry_count(self, job_id: str) -> int:
        return self.get_job(job_id).retries

    def attempt_count(self, job_id: str) -> int:
        return self.get_job(job_id).attempts

    def backoff_log(self, job_id: str) -> List[float]:
        return list(self.get_job(job_id).backoff_delays)

    def total_backoff(self, job_id: str) -> float:
        return sum(self.get_job(job_id).backoff_delays)

    def last_error(self, job_id: str) -> Optional[BaseException]:
        return self.get_job(job_id).last_error

    def stats(self) -> Dict[str, Dict[str, Any]]:
        return {
            job_id: {
                "attempts": job.attempts,
                "retries": job.retries,
                "backoff_delays": list(job.backoff_delays),
                "succeeded": job.succeeded,
                "last_error": repr(job.last_error) if job.last_error else None,
            }
            for job_id, job in self._jobs.items()
        }