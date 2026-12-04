"""JobQueue with retry support (standard library only)."""

import time
from typing import Any, Callable, Dict, List, Optional, Tuple


class JobQueue:
    """A minimal in-memory job queue with retry / exponential backoff.

    Backoff delays are recorded as data instead of being slept on, so
    processing stays fast and fully deterministic in tests.
    """

    MAX_ATTEMPTS = 4          # initial attempt + 3 retries
    BASE_DELAY = 1.0          # seconds: 1s, 2s, 4s

    def __init__(self, sleep: Callable[[float], None] = None) -> None:
        self._jobs: Dict[str, dict] = {}
        self._order: List[str] = []
        self._attempts: Dict[str, int] = {}          # attempts made per job
        self._delays: Dict[str, List[float]] = {}    # recorded backoff delays
        self._sleeps: List[dict] = []                # chronological log
        self._results: Dict[str, bool] = {}
        self._sleep = sleep if sleep is not None else (lambda _delay: None)

    # ------------------------------------------------------------------ queue

    def add_job(self, job_id: str, data: dict) -> None:
        if not isinstance(data, dict):
            raise TypeError("data must be a dict")
        if job_id in self._jobs:
            raise KeyError(f"job already exists: {job_id!r}")
        self._jobs[job_id] = data
        self._order.append(job_id)
        self._attempts[job_id] = 0
        self._delays[job_id] = []
        self._results[job_id] = None

    def get_job(self, job_id: str) -> Optional[dict]:
        return self._jobs.get(job_id)

    def job_ids(self) -> List[str]:
        return list(self._order)

    def __len__(self) -> int:
        return len(self._jobs)

    def __contains__(self, job_id: object) -> bool:
        return job_id in self._jobs

    # ------------------------------------------------------------- processing

    def process_job(self, job_id: str, processor: Callable) -> bool:
        """Run `processor(data)` for `job_id`, retrying on any exception.

        Up to MAX_ATTEMPTS (4) total attempts are made.  Between attempts an
        exponential backoff of 1s, 2s, 4s is *recorded* (never slept on).

        Returns True on the first successful attempt, False if every attempt
        raised.
        """
        if job_id not in self._jobs:
            raise KeyError(f"unknown job: {job_id!r}")

        data = self._jobs[job_id]

        for attempt in range(1, self.MAX_ATTEMPTS + 1):
            self._attempts[job_id] = attempt
            try:
                processor(data)
            except Exception:
                if attempt == self.MAX_ATTEMPTS:
                    self._results[job_id] = False
                    return False
                delay = self.BASE_DELAY * (2 ** (attempt - 1))
                self._delays[job_id].append(delay)
                self._sleeps.append(
                    {"job_id": job_id, "attempt": attempt, "delay": delay}
                )
                self._sleep(delay)          # no-op by default: delays are data
            else:
                self._results[job_id] = True
                return True

        self._results[job_id] = False      # unreachable, kept for clarity
        return False

    def process_all(self, processor: Callable) -> Dict[str, bool]:
        return {jid: self.process_job(jid, processor) for jid in self.job_ids()}

    # --------------------------------------------------------------- reporting

    def retry_count(self, job_id: str) -> int:
        """Number of retries performed (attempts minus the first one)."""
        self._require(job_id)
        return max(self._attempts[job_id] - 1, 0)

    def attempts(self, job_id: str) -> int:
        self._require(job_id)
        return self._attempts[job_id]

    def retry_delays(self, job_id: str) -> Tuple[float, ...]:
        self._require(job_id)
        return tuple(self._delays[job_id])

    def recorded_delays(self) -> List[dict]:
        return list(self._sleeps)

    def succeeded(self, job_id: str) -> Optional[bool]:
        self._require(job_id)
        return self._results[job_id]

    def _require(self, job_id: str) -> None:
        if job_id not in self._jobs:
            raise KeyError(f"unknown job: {job_id!r}")


if __name__ == "__main__":  # tiny demo
    queue = JobQueue()
    queue.add_job("a", {"payload": 1})

    calls = {"n": 0}

    def flaky(data):
        calls["n"] += 1
        if calls["n"] < 3:
            raise ValueError("boom")
        return data

    print(queue.process_job("a", flaky))            # True
    print(queue.retry_count("a"), queue.attempts("a"))   # 2 3
    print(queue.retry_delays("a"))                  # (1.0, 2.0)