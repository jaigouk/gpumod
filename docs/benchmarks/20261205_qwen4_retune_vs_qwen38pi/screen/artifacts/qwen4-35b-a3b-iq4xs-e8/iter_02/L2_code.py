from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

logger = logging.getLogger(__name__)

MAX_ATTEMPTS = 4
BACKOFF_DELAYS: Tuple[float, ...] = (1.0, 2.0, 4.0)


@dataclass
class Job:
    job_id: str
    data: Dict[str, Any]
    attempts: int = 0
    succeeded: bool = False
    delays: List[float] = field(default_factory=list)
    last_error: Optional[str] = None

    @property
    def retry_count(self) -> int:
        return max(self.attempts - 1, 0)

    @property
    def exhausted(self) -> bool:
        return not self.succeeded and self.attempts > 0


class JobQueue:
    def __init__(
        self,
        max_attempts: int = MAX_ATTEMPTS,
        backoff_delays: Iterable[float] = BACKOFF_DELAYS,
    ) -> None:
        self._jobs: Dict[str, Job] = {}
        self._order: List[str] = []
        self.max_attempts = max(1, int(max_attempts))
        self.backoff_delays: Tuple[float, ...] = tuple(float(d) for d in backoff_delays)

    # ------------------------------------------------------------------ jobs

    def add_job(self, job_id: str, data: Dict[str, Any]) -> None:
        if job_id in self._jobs:
            raise ValueError(f"Duplicate job id: {job_id!r}")
        self._jobs[job_id] = Job(job_id=job_id, data=dict(data))
        self._order.append(job_id)

    def remove_job(self, job_id: str) -> None:
        self._jobs.pop(job_id, None)
        if job_id in self._order:
            self._order.remove(job_id)

    def get_job(self, job_id: str) -> Job:
        try:
            return self._jobs[job_id]
        except KeyError:
            raise KeyError(f"Unknown job id: {job_id!r}") from None

    def __contains__(self, job_id: str) -> bool:
        return job_id in self._jobs

    def __len__(self) -> int:
        return len(self._jobs)

    # ------------------------------------------------------------- metrics

    def retry_count(self, job_id: str) -> int:
        return self.get_job(job_id).retry_count

    def attempt_count(self, job_id: str) -> int:
        return self.get_job(job_id).attempts

    def delays_for(self, job_id: str) -> List[float]:
        return list(self.get_job(job_id).delays)

    def pending_jobs(self) -> List[str]:
        return [job_id for job_id in self._order if not self._jobs[job_id].succeeded]

    def retry(self, job_id: str) -> None:
        """Reset a failed job so it can be processed again."""
        job = self.get_job(job_id)
        job.attempts = 0
        job.delays = []
        job.succeeded = False
        job.last_error = None

    # -------------------------------------------------------------- process

    def _backoff_delay(self, attempt: int) -> float:
        """Delay to apply after `attempt` (1-based); no sleeping occurs."""
        if not self.backoff_delays:
            return 0.0
        index = attempt - 1
        if index < len(self.backoff_delays):
            return self.backoff_delays[index]
        return self.backoff_delays[-1]

    def process_job(
        self, job_id: str, processor: Callable[[Dict[str, Any]], Any]
    ) -> bool:
        job = self.get_job(job_id)

        job.attempts = 0
        job.delays = []
        job.succeeded = False
        job.last_error = None

        for attempt in range(1, self.max_attempts + 1):
            job.attempts = attempt
            try:
                processor(job.data)
            except Exception as exc:  # any failure from the processor -> retry
                job.last_error = f"{type(exc).__name__}: {exc}"
                logger.warning(
                    "job %s failed on attempt %d/%d: %s",
                    job_id,
                    attempt,
                    self.max_attempts,
                    job.last_error,
                )
                if attempt < self.max_attempts:
                    delay = self._backoff_delay(attempt)
                    job.delays.append(delay)  # recorded, never slept
                    logger.debug("job %s would back off for %.3fs", job_id, delay)
                    continue
                logger.error("job %s exhausted after %d attempts", job_id, attempt)
                return False

            job.succeeded = True
            job.last_error = None
            logger.info("job %s succeeded on attempt %d", job_id, attempt)
            return True

        return False

    def process_all(self, processor: Callable[[Dict[str, Any]], Any]) -> Dict[str, bool]:
        return {job_id: self.process_job(job_id, processor) for job_id in list(self._order)}