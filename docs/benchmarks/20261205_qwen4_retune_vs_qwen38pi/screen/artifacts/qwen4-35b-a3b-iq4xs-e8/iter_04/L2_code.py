from typing import Any, Callable, Dict, List, Optional


class JobQueue:
    """Minimal job queue with retry semantics and recorded (non-blocking) backoff."""

    MAX_ATTEMPTS = 4          # initial attempt + 3 retries
    BASE_DELAY = 1.0          # seconds

    def __init__(self) -> None:
        self._jobs: Dict[str, Any] = {}
        self._retry_counts: Dict[str, int] = {}
        self._backoff_delays: Dict[str, List[float]] = {}
        self._statuses: Dict[str, str] = {}
        self._results: Dict[str, Any] = {}
        self._errors: Dict[str, Optional[BaseException]] = {}
        self._all_delays: List[float] = []

    # ------------------------------------------------------------------ setup

    def add_job(self, job_id: str, data: Any) -> None:
        if job_id in self._jobs:
            raise ValueError(f"duplicate job_id: {job_id!r}")
        self._jobs[job_id] = data
        self._retry_counts[job_id] = 0
        self._backoff_delays[job_id] = []
        self._statuses[job_id] = "queued"
        self._results[job_id] = None
        self._errors[job_id] = None

    def __contains__(self, job_id: str) -> bool:
        return job_id in self._jobs

    def __len__(self) -> int:
        return len(self._jobs)

    def get_data(self, job_id: str) -> Any:
        return self._jobs[job_id]

    # ------------------------------------------------------------- reporting

    def retry_count(self, job_id: str) -> int:
        return self._retry_counts.get(job_id, 0)

    def backoff_delays(self, job_id: str) -> List[float]:
        return list(self._backoff_delays.get(job_id, ()))

    def all_backoff_delays(self) -> List[float]:
        return list(self._all_delays)

    def status(self, job_id: str) -> str:
        return self._statuses.get(job_id, "missing")

    def result(self, job_id: str) -> Any:
        return self._results.get(job_id)

    def error(self, job_id: str) -> Optional[BaseException]:
        return self._errors.get(job_id)

    # -------------------------------------------------------------- execution

    def process_job(self, job_id: str, processor: Callable) -> bool:
        """Run processor(data), retrying up to MAX_ATTEMPTS - 1 times.

        Backoff delays are exponential (1s, 2s, 4s) but are only recorded,
        never slept on. Returns True on the first successful attempt,
        False if every attempt raised.
        """
        if job_id not in self._jobs:
            raise KeyError(f"unknown job_id: {job_id!r}")

        data = self._jobs[job_id]
        delays: List[float] = []
        last_error: Optional[BaseException] = None

        for attempt in range(self.MAX_ATTEMPTS):
            if attempt > 0:
                delay = self.BASE_DELAY * (2 ** (attempt - 1))
                self._retry_counts[job_id] = attempt
                delays.append(delay)
                self._backoff_delays[job_id] = list(delays)
                self._all_delays.append(delay)
                self._statuses[job_id] = "retrying"
                # no sleep: backoff is recorded only

            try:
                result = processor(data)
            except Exception as exc:  # noqa: BLE001 - any failure is retried
                last_error = exc
                continue

            self._retry_counts[job_id] = attempt
            self._backoff_delays[job_id] = list(delays)
            self._results[job_id] = result
            self._errors[job_id] = None
            self._statuses[job_id] = "done"
            return True

        self._retry_counts[job_id] = self.MAX_ATTEMPTS - 1
        self._backoff_delays[job_id] = list(delays)
        self._results[job_id] = None
        self._errors[job_id] = last_error
        self._statuses[job_id] = "failed"
        return False