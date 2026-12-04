"""JobQueue with retry/backoff support. Standard library only."""

from __future__ import annotations

import time
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

__all__ = ["JobQueue", "JobRecord", "JobNotFoundError"]


class JobNotFoundError(KeyError):
    """Raised when a job_id has not been added to the queue."""


@dataclass
class JobRecord:
    job_id: str
    data: Any = None
    queued_at: float = 0.0
    attempts: int = 0
    retries: int = 0
    backoff_delays: List[float] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    result: Any = None
    succeeded: Optional[bool] = None


class JobQueue:
    """FIFO job queue that retries failing processors with exponential backoff.

    Backoff delays are recorded as data and are never slept on by default.
    """

    MAX_ATTEMPTS = 4          # 1 initial attempt + 3 retries
    BASE_DELAY = 1.0          # seconds; delays are 1s, 2s, 4s
    BACKOFF_FACTOR = 2.0

    def __init__(
        self,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: bool = False,
    ) -> None:
        self._records: "OrderedDict[str, JobRecord]" = OrderedDict()
        self._clock = clock
        self._sleep = bool(sleep)

    # ------------------------------------------------------------------ queue

    def add_job(self, job_id: str, data: Any) -> None:
        if not isinstance(job_id, str) or not job_id:
            raise ValueError("job_id must be a non-empty string")
        self._records[job_id] = JobRecord(
            job_id=job_id,
            data=data if not isinstance(data, dict) else dict(data),
            queued_at=self._clock(),
        )

    def __len__(self) -> int:
        return len(self._records)

    def __contains__(self, job_id: object) -> bool:
        return job_id in self._records

    def job_ids(self) -> List[str]:
        return list(self._records)

    # -------------------------------------------------------------- processing

    def process_job(self, job_id: str, processor: Callable[[Any], Any]) -> bool:
        """Run `processor(data)` for `job_id`, retrying failures up to MAX_ATTEMPTS.

        Returns True on the first successful attempt, False if every attempt raised.
        """
        record = self._require(job_id)
        if not callable(processor):
            raise TypeError("processor must be callable")

        record.attempts = 0
        record.retries = 0
        record.backoff_delays = []
        record.errors = []
        record.result = None
        record.succeeded = None

        for attempt in range(1, self.MAX_ATTEMPTS + 1):
            record.attempts = attempt
            try:
                result = processor(record.data)
            except Exception as exc:
                record.errors.append(f"{type(exc).__name__}: {exc}")
                if attempt >= self.MAX_ATTEMPTS:
                    break
                delay = self.retry_delay(attempt)
                record.backoff_delays.append(delay)
                record.retries += 1
                self._wait(delay)
                continue

            record.result = result
            record.retries = attempt - 1
            record.succeeded = True
            return True

        record.retries = record.attempts - 1
        record.succeeded = False
        return False

    def retry(self, job_id: str, processor: Callable[[Any], Any]) -> bool:
        """Re-run a previously processed job under the same retry policy."""
        return self.process_job(job_id, processor)

    # --------------------------------------------------------------- backoff

    def retry_delay(self, attempt: int) -> float:
        """Delay in seconds to use after a failed `attempt` (1-indexed)."""
        if attempt < 1:
            raise ValueError("attempt must be >= 1")
        if attempt >= self.MAX_ATTEMPTS:
            return 0.0
        return self.BASE_DELAY * (self.BACKOFF_FACTOR ** (attempt - 1))

    def _wait(self, delay: float) -> None:
        # Delays are intentionally recorded, not slept on, unless explicitly asked for.
        if self._sleep and delay > 0:
            time.sleep(delay)

    # ------------------------------------------------------------ accessors

    def _require(self, job_id: str) -> JobRecord:
        try:
            return self._records[job_id]
        except KeyError:
            raise JobNotFoundError(job_id) from None

    def record(self, job_id: str) -> JobRecord:
        return self._require(job_id)

    def get_data(self, job_id: str) -> Any:
        return self._require(job_id).data

    def attempts(self, job_id: str) -> int:
        return self._require(job_id).attempts

    def retry_count(self, job_id: str) -> int:
        return self._require(job_id).retries

    def backoff_delays(self, job_id: str) -> List[float]:
        return list(self._require(job_id).backoff_delays)

    def errors(self, job_id: str) -> List[str]:
        return list(self._require(job_id).errors)

    def succeeded(self, job_id: str) -> Optional[bool]:
        return self._require(job_id).succeeded

    def retry_counts(self) -> Dict[str, int]:
        return {jid: rec.retries for jid, rec in self._records.items()}


if __name__ == "__main__":
    q = JobQueue()
    q.add_job("alpha", {"n": 3})
    q.add_job("beta", {"n": 0})

    calls: Dict[str, int] = {}

    def flaky(data: Mapping[str, Any]) -> str:
        calls["alpha"] = calls.get("alpha", 0) + 1
        if calls["alpha"] < 3:
            raise RuntimeError("boom")
        return "ok"

    def broken(data: Mapping[str, Any]) -> str:
        raise ValueError("always fails")

    print(q.process_job("alpha", flaky))   # True
    print(q.backoff_delays("alpha"))       # [1.0, 2.0]
    print(q.retry_count("alpha"))         # 2
    print(q.process_job("beta", broken))   # False
    print(q.backoff_delays("beta"))        # [1.0, 2.0, 4.0]
    print(q.retry_count("beta"))          # 3
    print(q.attempts("beta"))             # 4