import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional


class JobNotFoundError(KeyError):
    """Raised when a job_id is not present in the queue."""


@dataclass
class Job:
    job_id: str
    data: Any
    attempts: int = 0
    retries: int = 0
    delays: List[float] = field(default_factory=list)
    succeeded: bool = False
    error: Optional[str] = None

    @property
    def backoff_schedule(self) -> List[float]:
        return list(self.delays)


class JobQueue:
    """A minimal in-memory job queue with retry/backoff support."""

    MAX_ATTEMPTS = 4          # initial attempt + 3 retries
    BASE_DELAY = 1.0          # seconds; grows exponentially

    def __init__(self) -> None:
        self._jobs: Dict[str, Job] = {}
        self._order: List[str] = []

    # ------------------------------------------------------------------ add

    def add_job(self, job_id: str, data: Any) -> Job:
        if job_id in self._jobs:
            raise KeyError(f"job {job_id!r} already exists")
        job = Job(job_id=job_id, data=data)
        self._jobs[job_id] = job
        self._order.append(job_id)
        return job

    # --------------------------------------------------------------- lookup

    def _get(self, job_id: str) -> Job:
        try:
            return self._jobs[job_id]
        except KeyError:
            raise JobNotFoundError(job_id) from None

    def get_job(self, job_id: str) -> Job:
        return self._get(job_id)

    def retry_count(self, job_id: str) -> int:
        return self._get(job_id).retries

    def attempts(self, job_id: str) -> int:
        return self._get(job_id).attempts

    def recorded_delays(self, job_id: str) -> List[float]:
        return list(self._get(job_id).delays)

    def __contains__(self, job_id: str) -> bool:
        return job_id in self._jobs

    def __len__(self) -> int:
        return len(self._jobs)

    # ------------------------------------------------------------ backoff

    def _delay_for_retry(self, retry_index: int) -> float:
        """Delay applied *before* retry number `retry_index` (1-based)."""
        return self.BASE_DELAY * (2 ** (retry_index - 1))

    # ------------------------------------------------------------- process

    def process_job(self, job_id: str, processor: Callable[[Any], Any]) -> bool:
        job = self._get(job_id)

        # Reset any previous run's bookkeeping.
        job.attempts = 0
        job.retries = 0
        job.delays = []
        job.succeeded = False
        job.error = None

        for attempt in range(1, self.MAX_ATTEMPTS + 1):
            job.attempts = attempt
            try:
                processor(job.data)
            except Exception as exc:            # noqa: BLE001 - retry on anything
                job.error = f"{type(exc).__name__}: {exc}"

                if attempt == self.MAX_ATTEMPTS:
                    job.succeeded = False
                    return False

                retry_index = attempt           # 1st retry -> 1s, 2nd -> 2s, 3rd -> 4s
                delay = self._delay_for_retry(retry_index)
                job.delays.append(delay)
                job.retries = retry_index
                # Recorded, never actually slept.
            else:
                job.succeeded = True
                job.error = None
                return True

        job.succeeded = False
        return False

    # --------------------------------------------------------------- drain

    def process_all(self, processor: Callable[[Any], Any]) -> Dict[str, bool]:
        return {job_id: self.process_job(job_id, processor) for job_id in list(self._order)}


if __name__ == "__main__":  # tiny demo / self-check

    calls = {"n": 0}

    def flaky(data):
        calls["n"] += 1
        if calls["n"] < 3:
            raise ValueError("boom")
        return data["value"]

    q = JobQueue()
    q.add_job("j1", {"value": 42})
    assert q.process_job("j1", flaky) is True
    assert q.attempts("j1") == 3
    assert q.retry_count("j1") == 2
    assert q.recorded_delays("j1") == [1.0, 2.0]

    def always_fails(data):
        raise RuntimeError("nope")

    q.add_job("j2", {"value": 0})
    assert q.process_job("j2", always_fails) is False
    assert q.attempts("j2") == 4
    assert q.retry_count("j2") == 3
    assert q.recorded_delays("j2") == [1.0, 2.0, 4.0]

    def instant(data):
        return True

    q.add_job("j3", {})
    assert q.process_job("j3", instant) is True
    assert q.recorded_delays("j3") == []
    print("ok")