"""Job queue with bounded, non-blocking retry support."""

import time
from typing import Any, Callable, Dict, List, Optional


class JobQueue:
    """A minimal in-memory job queue with retry/backoff bookkeeping."""

    MAX_ATTEMPTS = 4          # initial attempt + 3 retries
    BACKOFF_BASE = 1.0        # seconds; first retry delay
    RETRYABLE = (Exception,)  # retry on any exception from the processor

    def __init__(self) -> None:
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._retry_counts: Dict[str, int] = {}
        self._backoff_delays: Dict[str, List[float]] = {}
        self._results: Dict[str, Optional[bool]] = {}

    # ------------------------------------------------------------------
    # Queue management
    # ------------------------------------------------------------------
    def add_job(self, job_id: str, data: dict) -> None:
        """Register a job and reset any prior retry bookkeeping for it."""
        self._jobs[job_id] = dict(data)
        self._retry_counts[job_id] = 0
        self._backoff_delays[job_id] = []
        self._results[job_id] = None

    def remove_job(self, job_id: str) -> None:
        for store in (self._jobs, self._retry_counts, self._backoff_delays, self._results):
            store.pop(job_id, None)

    def __contains__(self, job_id: str) -> bool:
        return job_id in self._jobs

    def __len__(self) -> int:
        return len(self._jobs)

    def get_job(self, job_id: str) -> dict:
        return dict(self._jobs[job_id])

    # ------------------------------------------------------------------
    # Processing with retry
    # ------------------------------------------------------------------
    def process_job(self, job_id: str, processor: Callable[[dict], Any]) -> bool:
        """
        Run `processor(data)` for the job, retrying with exponential backoff.

        * Up to MAX_ATTEMPTS total attempts (1 initial + 3 retries).
        * Backoff delays (1s, 2s, 4s) are recorded as data, never slept on.
        * Returns True on the first successful attempt, False if all attempts raise.
        """
        if job_id not in self._jobs:
            raise KeyError(f"unknown job_id: {job_id!r}")

        data = self._jobs[job_id]
        self._retry_counts[job_id] = 0
        self._backoff_delays[job_id] = []
        self._results[job_id] = None

        delays = self._backoff_delays[job_id]
        last_error: Optional[BaseException] = None

        for attempt in range(self.MAX_ATTEMPTS):
            if attempt > 0:
                # Record (but do not perform) the exponential backoff delay.
                delays.append(self.backoff_delay(attempt))
                self._retry_counts[job_id] = attempt

            try:
                processor(data)
            except self.RETRYABLE as exc:
                last_error = exc
                continue

            self._results[job_id] = True
            return True

        self._results[job_id] = False
        self.last_error = last_error
        return False

    # ------------------------------------------------------------------
    # Backoff helpers / introspection
    # ------------------------------------------------------------------
    def backoff_delay(self, retry_index: int) -> float:
        """Delay in seconds before retry number `retry_index` (1-based)."""
        return self.BACKOFF_BASE * (2 ** (retry_index - 1))

    def retry_count(self, job_id: str) -> int:
        return self._retry_counts.get(job_id, 0)

    def backoff_delays(self, job_id: str) -> List[float]:
        return list(self._backoff_delays.get(job_id, []))

    def result(self, job_id: str) -> Optional[bool]:
        return self._results.get(job_id)

    def pending_jobs(self) -> List[str]:
        return [jid for jid, ok in self._results.items() if ok is None]

    def failed_jobs(self) -> List[str]:
        return [jid for jid, ok in self._results.items() if ok is False]

    def succeeded_jobs(self) -> List[str]:
        return [jid for jid, ok in self._results.items() if ok is True]


if __name__ == "__main__":
    queue = JobQueue()
    queue.add_job("alpha", {"payload": 1})

    calls = {"n": 0}

    def flaky(data: dict) -> str:
        calls["n"] += 1
        if calls["n"] < 3:
            raise RuntimeError("boom")
        return f"processed {data}"

    print(queue.process_job("alpha", flaky))        # True
    print(queue.retry_count("alpha"))               # 2
    print(queue.backoff_delays("alpha"))            # [1.0, 2.0]

    def always_fails(data: dict) -> str:
        raise ValueError("nope")

    print(queue.process_job("alpha", always_fails)) # False
    print(queue.retry_count("alpha"))               # 3
    print(queue.backoff_delays("alpha"))            # [1.0, 2.0, 4.0]