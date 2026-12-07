"""JobQueue with bounded retries and recorded exponential backoff.

Standard library only. Delays are computed and recorded, never actually slept.
"""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, List, Optional

__all__ = ["Job", "JobQueue"]


class Job:
    """A single unit of work plus its retry bookkeeping."""

    __slots__ = (
        "job_id",
        "data",
        "attempts",
        "retry_count",
        "delays",
        "status",
        "result",
        "last_error",
    )

    def __init__(self, job_id: str, data: dict) -> None:
        self.job_id = job_id
        self.data = data
        self.attempts: int = 0
        self.retry_count: int = 0
        self.delays: List[float] = []
        self.status: str = "pending"
        self.result: Any = None
        self.last_error: Optional[BaseException] = None

    def reset(self) -> None:
        self.attempts = 0
        self.retry_count = 0
        self.delays = []
        self.status = "pending"
        self.result = None
        self.last_error = None

    def __repr__(self) -> str:  # pragma: no cover - debugging helper
        return (
            f"Job(job_id={self.job_id!r}, status={self.status!r}, "
            f"attempts={self.attempts}, retry_count={self.retry_count}, "
            f"delays={self.delays})"
        )


class JobQueue:
    """In-memory job queue with retry / exponential-backoff tracking."""

    MAX_ATTEMPTS = 4  # 1 initial attempt + 3 retries
    BASE_DELAY = 1.0  # seconds -> 1, 2, 4

    def __init__(
        self,
        max_attempts: int = MAX_ATTEMPTS,
        base_delay: float = BASE_DELAY,
        sleeper: Optional[Callable[[float], None]] = None,
    ) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        self._jobs: Dict[str, Job] = {}
        self._order: List[str] = []
        self.max_attempts = max_attempts
        self.base_delay = base_delay
        self.sleeper = sleeper  # kept as None: delays are recorded, not slept
        self.recorded_delays: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------ jobs

    def add_job(self, job_id: str, data: dict) -> Job:
        job = Job(job_id, data)
        if job_id not in self._jobs:
            self._order.append(job_id)
        self._jobs[job_id] = job
        return job

    def get_job(self, job_id: str) -> Job:
        try:
            return self._jobs[job_id]
        except KeyError:
            raise KeyError(f"unknown job_id: {job_id!r}") from None

    def job_ids(self) -> List[str]:
        return list(self._order)

    def pending(self) -> List[str]:
        return [jid for jid in self._order if self._jobs[jid].status == "pending"]

    def remove_job(self, job_id: str) -> None:
        self._jobs.pop(job_id, None)
        if job_id in self._order:
            self._order.remove(job_id)

    # ----------------------------------------------------------------- retry

    def backoff_delay(self, attempt: int) -> float:
        """Delay to wait *after* the 1-based `attempt` that just failed.

        attempt 1 -> 1.0s, attempt 2 -> 2.0s, attempt 3 -> 4.0s
        """
        return self.base_delay * (2 ** (attempt - 1))

    def retry(self, job: Job, failed_attempt: int, error: BaseException) -> Optional[float]:
        """Bookkeep a failed attempt.

        Returns the scheduled backoff delay, or None when retries are exhausted.
        Does not sleep; the delay is only recorded as data.
        """
        job.last_error = error
        job.retry_count = failed_attempt - 1  # retries actually performed so far

        if failed_attempt >= self.max_attempts:
            job.status = "failed"
            return None

        delay = self.backoff_delay(failed_attempt)
        job.delays.append(delay)
        job.status = "retrying"
        self.recorded_delays.append(
            {
                "job_id": job.job_id,
                "attempt": failed_attempt,
                "retry": failed_attempt,
                "delay": delay,
                "error": repr(error),
            }
        )
        if self.sleeper is not None:  # opt-in only; default path never sleeps
            self.sleeper(delay)
        return delay

    # ----------------------------------------------------------------- drive

    def process_job(self, job_id: str, processor: Callable[[dict], Any]) -> bool:
        """Run `processor(job.data)`, retrying up to 3 times on exception.

        Returns True as soon as an attempt succeeds, False if all 4 attempts raise.
        Backoff delays (1s, 2s, 4s) are recorded on the job, never slept.
        """
        job = self.get_job(job_id)
        job.reset()

        for attempt in range(1, self.max_attempts + 1):
            job.attempts = attempt
            try:
                result = processor(job.data)
            except Exception as exc:  # noqa: BLE001 - any failure triggers retry
                self.retry(job, attempt, exc)
                continue
            job.result = result
            job.status = "succeeded"
            job.last_error = None
            return True

        return False

    # ------------------------------------------------------------ reporting

    def retry_count(self, job_id: str) -> int:
        return self.get_job(job_id).retry_count

    def retry_delays(self, job_id: str) -> List[float]:
        return list(self.get_job(job_id).delays)

    def attempts(self, job_id: str) -> int:
        return self.get_job(job_id).attempts

    def summary(self) -> Dict[str, Any]:
        return {
            job_id: {
                "status": job.status,
                "attempts": job.attempts,
                "retry_count": job.retry_count,
                "delays": list(job.delays),
            }
            for job_id, job in self._jobs.items()
        }


if __name__ == "__main__":  # pragma: no cover - demo
    def flaky(payload: dict) -> str:
        if len(payload.get("calls", [])) < 2:
            payload["calls"].append(True)
            raise RuntimeError("transient failure")
        return "ok"

    queue = JobQueue()
    queue.add_job("job-1", {"calls": []})
    print(queue.process_job("job-1", flaky))          # True after 2 attempts
    print(queue.summary()["job-1"])

    def always_fails(payload: dict) -> str:
        raise ValueError("permanent")

    queue.add_job("job-2", {})
    print(queue.process_job("job-2", always_fails))   # False
    print(queue.retry_delays("job-2"))                # [1.0, 2.0, 4.0]