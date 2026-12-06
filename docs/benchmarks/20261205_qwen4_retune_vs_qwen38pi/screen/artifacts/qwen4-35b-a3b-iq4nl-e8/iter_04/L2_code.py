import time
from typing import Any, Callable, Dict, List, Optional


class JobQueue:
    """Minimal job queue with retry support and recorded exponential backoff."""

    MAX_ATTEMPTS = 4                      # 1 initial attempt + 3 retries
    BACKOFF_DELAYS = (1.0, 2.0, 4.0)      # seconds; recorded, never slept

    def __init__(self) -> None:
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._order: List[str] = []
        self._retries: Dict[str, int] = {}
        self._attempts: Dict[str, int] = {}
        self._delays: Dict[str, List[float]] = {}
        self._results: Dict[str, bool] = {}

    # ------------------------------------------------------------------ #
    # Queue management
    # ------------------------------------------------------------------ #
    def add_job(self, job_id: str, data: Dict[str, Any]) -> str:
        if not isinstance(job_id, str):
            raise TypeError("job_id must be a str")
        if not isinstance(data, dict):
            raise TypeError("data must be a dict")
        if job_id not in self._jobs:
            self._order.append(job_id)
        self._jobs[job_id] = dict(data)
        self._reset(job_id)
        return job_id

    def retry(self, job_id: str) -> bool:
        """Re-arm a job: clears its retry count, backoff log and result."""
        self._require(job_id)
        self._reset(job_id)
        return True

    def _reset(self, job_id: str) -> None:
        self._retries[job_id] = 0
        self._attempts[job_id] = 0
        self._delays[job_id] = []
        self._results.pop(job_id, None)

    def _require(self, job_id: str) -> Dict[str, Any]:
        if job_id not in self._jobs:
            raise KeyError(f"unknown job_id: {job_id!r}")
        return self._jobs[job_id]

    # ------------------------------------------------------------------ #
    # Introspection
    # ------------------------------------------------------------------ #
    def jobs(self) -> List[str]:
        return list(self._order)

    def get_data(self, job_id: str) -> Dict[str, Any]:
        return dict(self._require(job_id))

    def retry_count(self, job_id: str) -> int:
        return self._retries.get(job_id, 0)

    def attempt_count(self, job_id: str) -> int:
        return self._attempts.get(job_id, 0)

    def retry_delays(self, job_id: str) -> List[float]:
        return list(self._delays.get(job_id, []))

    def result(self, job_id: str) -> Optional[bool]:
        return self._results.get(job_id)

    # ------------------------------------------------------------------ #
    # Processing with retry
    # ------------------------------------------------------------------ #
    def process_job(self, job_id: str, processor: Callable[[Dict[str, Any]], Any]) -> bool:
        """Run `processor(data)` with up to MAX_ATTEMPTS tries.

        Records the exponential-backoff delays that would have been slept
        instead of sleeping.  Returns True on the first successful attempt,
        False if every attempt raises.
        """
        data = self._require(job_id)
        if not callable(processor):
            raise TypeError("processor must be callable")

        self._retries.setdefault(job_id, 0)
        self._attempts.setdefault(job_id, 0)
        self._delays.setdefault(job_id, [])

        for attempt in range(1, self.MAX_ATTEMPTS + 1):
            self._attempts[job_id] = attempt
            self._retries[job_id] = attempt - 1
            try:
                processor(data)
            except Exception:
                if attempt < self.MAX_ATTEMPTS:
                    delay = self.BACKOFF_DELAYS[attempt - 1]
                    self._delays[job_id].append(delay)
                continue
            self._results[job_id] = True
            return True

        self._results[job_id] = False
        return False


if __name__ == "__main__":
    q = JobQueue()
    q.add_job("a", {"n": 1})

    calls = []

    def flaky(data):
        calls.append(dict(data))
        if len(calls) < 3:
            raise ValueError("boom")
        return "ok"

    print(q.process_job("a", flaky))          # True
    print(q.attempt_count("a"))               # 3
    print(q.retry_count("a"))                 # 2
    print(q.retry_delays("a"))                # [1.0, 2.0]

    def always_fails(data):
        raise RuntimeError("nope")

    print(q.process_job("a", always_fails))   # False
    print(q.retry_delays("a"))                # [1.0, 1.0, 2.0, 4.0]
    print(time.sleep)                         # never actually called