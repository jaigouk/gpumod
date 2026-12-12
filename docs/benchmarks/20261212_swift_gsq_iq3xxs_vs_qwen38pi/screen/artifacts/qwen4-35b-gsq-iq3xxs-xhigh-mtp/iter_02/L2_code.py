import time
from typing import Any, Callable, Dict, List, Optional


class JobQueue:
    """A minimal job queue with retrying job processing."""

    MAX_ATTEMPTS = 4                # 1 initial attempt + 3 retries
    BACKOFF_DELAYS = (1.0, 2.0, 4.0)  # exponential backoff, in seconds

    def __init__(self) -> None:
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._attempts: Dict[str, int] = {}
        self._retry_counts: Dict[str, int] = {}
        self._delays: Dict[str, List[float]] = {}
        self._errors: Dict[str, List[BaseException]] = {}
        self._results: Dict[str, bool] = {}

    # ------------------------------------------------------------------ #
    # Queue management
    # ------------------------------------------------------------------ #
    def add_job(self, job_id: str, data: Dict[str, Any]) -> None:
        if not isinstance(job_id, str):
            raise TypeError("job_id must be a str")
        if job_id in self._jobs:
            raise ValueError(f"job already exists: {job_id!r}")
        if not isinstance(data, dict):
            raise TypeError("data must be a dict")
        self._jobs[job_id] = data
        self._attempts[job_id] = 0
        self._retry_counts[job_id] = 0
        self._delays[job_id] = []
        self._errors[job_id] = []
        self._results[job_id] = False

    def remove_job(self, job_id: str) -> None:
        self._jobs.pop(job_id, None)
        self._attempts.pop(job_id, None)
        self._retry_counts.pop(job_id, None)
        self._delays.pop(job_id, None)
        self._errors.pop(job_id, None)
        self._results.pop(job_id, None)

    def __contains__(self, job_id: str) -> bool:
        return job_id in self._jobs

    def __len__(self) -> int:
        return len(self._jobs)

    # ------------------------------------------------------------------ #
    # Processing with retries
    # ------------------------------------------------------------------ #
    def process_job(self, job_id: str, processor: Callable) -> bool:
        """Run `processor(data)` for `job_id`, retrying up to MAX_ATTEMPTS times.

        Delays are recorded as data (exponential backoff: 1s, 2s, 4s) and
        never actually slept. Returns True on the first successful attempt,
        False if every attempt raised.
        """
        if job_id not in self._jobs:
            raise KeyError(f"unknown job: {job_id!r}")
        if not callable(processor):
            raise TypeError("processor must be callable")

        data = self._jobs[job_id]

        # Reset per-run bookkeeping so a job can be processed more than once.
        self._attempts[job_id] = 0
        self._retry_counts[job_id] = 0
        self._delays[job_id] = []
        self._errors[job_id] = []

        for attempt in range(1, self.MAX_ATTEMPTS + 1):
            self._attempts[job_id] = attempt
            try:
                processor(data)
            except BaseException as exc:  # noqa: BLE001 - retry on any failure
                self._errors[job_id].append(exc)
                if attempt >= self.MAX_ATTEMPTS:
                    break
                delay = self.BACKOFF_DELAYS[attempt - 1]
                self._delays[job_id].append(delay)
                self._retry_counts[job_id] = attempt  # retries scheduled so far
                # No sleeping: time.sleep(delay) is deliberately NOT called.
                continue
            else:
                self._results[job_id] = True
                return True

        self._results[job_id] = False
        return False

    # ------------------------------------------------------------------ #
    # Introspection
    # ------------------------------------------------------------------ #
    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        return self._jobs.get(job_id)

    def attempt_count(self, job_id: str) -> int:
        return self._attempts.get(job_id, 0)

    def retry_count(self, job_id: str) -> int:
        return self._retry_counts.get(job_id, 0)

    def delays(self, job_id: str) -> List[float]:
        return list(self._delays.get(job_id, []))

    def total_delay(self, job_id: str) -> float:
        return sum(self._delays.get(job_id, []))

    def errors(self, job_id: str) -> List[BaseException]:
        return list(self._errors.get(job_id, []))

    def succeeded(self, job_id: str) -> bool:
        return self._results.get(job_id, False)

    def stats(self) -> Dict[str, Dict[str, Any]]:
        out: Dict[str, Dict[str, Any]] = {}
        for job_id in self._jobs:
            out[job_id] = {
                "attempts": self._attempts.get(job_id, 0),
                "retries": self._retry_counts.get(job_id, 0),
                "delays": list(self._delays.get(job_id, [])),
                "total_delay": sum(self._delays.get(job_id, [])),
                "errors": [repr(e) for e in self._errors.get(job_id, [])],
                "succeeded": self._results.get(job_id, False),
            }
        return out