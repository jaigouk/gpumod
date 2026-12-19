"""Job queue with retry + exponential backoff (recorded, never slept)."""

from typing import Any, Callable, Dict, List, Optional


class JobQueue:
    """A minimal in-memory job queue.

    Jobs are identified by an opaque ``str`` id and carry an arbitrary
    ``dict`` payload.  ``process_job`` runs a user-supplied processor and,
    on failure, retries with exponential backoff.  Backoff delays are
    *recorded as data* rather than actually slept.
    """

    BACKOFF_BASE = 1.0          # seconds for the first retry delay
    MAX_RETRIES = 3             # retries after the initial attempt
    MAX_ATTEMPTS = MAX_RETRIES + 1  # 4 attempts total

    def __init__(self, sleep: Optional[Callable[[float], None]] = None) -> None:
        self._jobs: Dict[str, Any] = {}
        self._retry_counts: Dict[str, int] = {}
        self._backoff_delays: Dict[str, List[float]] = {}
        self._sleep_hook = sleep  # None => never actually sleep

    # ------------------------------------------------------------------
    # Queue management
    # ------------------------------------------------------------------
    def add_job(self, job_id: str, data: dict) -> None:
        """Enqueue ``data`` under ``job_id``."""
        if not isinstance(job_id, str):
            raise TypeError(f"job_id must be a str, got {type(job_id).__name__}")
        self._jobs[job_id] = data
        self._retry_counts.setdefault(job_id, 0)
        self._backoff_delays.setdefault(job_id, [])

    def get_job(self, job_id: str) -> dict:
        return self._jobs[job_id]

    def has_job(self, job_id: str) -> bool:
        return job_id in self._jobs

    def remove_job(self, job_id: str) -> None:
        self._jobs.pop(job_id, None)
        self._retry_counts.pop(job_id, None)
        self._backoff_delays.pop(job_id, None)

    def backoff_delay(self, retry_index: int) -> float:
        """Delay (seconds) for the 1-based retry index: 1s, 2s, 4s, ..."""
        if retry_index < 1:
            raise ValueError("retry_index must be >= 1")
        return self.BACKOFF_BASE * (2 ** (retry_index - 1))

    def retry_count(self, job_id: str) -> int:
        """Number of retries performed so far for ``job_id``."""
        return self._retry_counts.get(job_id, 0)

    def backoff_delays(self, job_id: str) -> List[float]:
        """Recorded backoff delays (seconds) for ``job_id``."""
        return list(self._backoff_delays.get(job_id, []))

    def attempts_used(self, job_id: str) -> int:
        return self.retry_count(job_id) + 1 if self.has_job(job_id) else 0

    # ------------------------------------------------------------------
    # Processing / retry
    # ------------------------------------------------------------------
    def process_job(self, job_id: str, processor: Callable[[dict], Any]) -> bool:
        """Run ``processor(data)`` for ``job_id``.

        * Attempts the processor up to ``MAX_ATTEMPTS`` times
          (1 initial attempt + ``MAX_RETRIES`` retries).
        * Between attempts, the exponential backoff delay for that retry is
          computed and *recorded* (1s, then 2s, then 4s).  No real sleeping
          happens unless an explicit ``sleep`` callable was injected into the
          constructor.
        * Returns ``True`` on the first attempt that completes without
          raising, otherwise ``False`` after all attempts fail.
        """
        if job_id not in self._jobs:
            raise KeyError(f"unknown job_id: {job_id!r}")
        if not callable(processor):
            raise TypeError("processor must be callable")

        data = self._jobs[job_id]
        self._retry_counts.setdefault(job_id, 0)
        delays = self._backoff_delays.setdefault(job_id, [])

        for attempt in range(1, self.MAX_ATTEMPTS + 1):
            try:
                processor(data)
                return True
            except Exception:
                if attempt == self.MAX_ATTEMPTS:
                    return False
                delay = self.backoff_delay(attempt)
                delays.append(delay)
                self._retry_counts[job_id] += 1
                if self._sleep_hook is not None:
                    self._sleep_hook(delay)

        return False

    # Alias: ``retry`` is the user-facing name for the retry behaviour.
    def retry(self, job_id: str, processor: Callable[[dict], Any]) -> bool:
        return self.process_job(job_id, processor)

    def __repr__(self) -> str:
        return f"<JobQueue jobs={len(self._jobs)}>"


if __name__ == "__main__":
    q = JobQueue()  # no sleeping: delays are recorded only

    def flaky(data: dict) -> str:
        if data["attempts"] < 3:
            data["attempts"] += 1
            raise RuntimeError("boom")
        return "ok"

    q.add_job("job-1", {"attempts": 0})

    print(q.process_job("job-1", flaky))            # True
    print(q.retry_count("job-1"))                   # 2
    print(q.backoff_delays("job-1"))                # [1.0, 2.0]

    def always_fails(data: dict) -> None:
        raise RuntimeError("boom")

    q.add_job("job-2", {})
    print(q.process_job("job-2", always_fails))     # False
    print(q.retry_count("job-2"))                   # 3
    print(q.backoff_delays("job-2"))                # [1.0, 2.0, 4.0]