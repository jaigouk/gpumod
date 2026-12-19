import time
from typing import Any, Callable, Dict, List, Optional

try:
    from typing import Protocol
except ImportError:  # Python < 3.8
    Protocol = object


class JobQueue:
    MAX_ATTEMPTS = 4
    BASE_DELAY = 1.0  # seconds; doubles each retry -> 1s, 2s, 4s

    def __init__(self) -> None:
        self._jobs: Dict[str, Any] = {}
        self._attempts: Dict[str, int] = {}
        self._retry_counts: Dict[str, int] = {}
        self._delays: Dict[str, List[float]] = {}
        self._results: Dict[str, bool] = {}

    # ------------------------------------------------------------------ jobs

    def add_job(self, job_id: str, data: Any) -> None:
        self._jobs[job_id] = data
        self._attempts[job_id] = 0
        self._retry_counts[job_id] = 0
        self._delays[job_id] = []
        self._results[job_id] = False

    def has_job(self, job_id: str) -> bool:
        return job_id in self._jobs

    def get_data(self, job_id: str) -> Any:
        if job_id not in self._jobs:
            raise KeyError(f"unknown job id: {job_id!r}")
        return self._jobs[job_id]

    # --------------------------------------------------------------- metrics

    def retry_count(self, job_id: str) -> int:
        return self._retry_counts.get(job_id, 0)

    def attempt_count(self, job_id: str) -> int:
        return self._attempts.get(job_id, 0)

    def recorded_delays(self, job_id: str) -> List[float]:
        return list(self._delays.get(job_id, []))

    def succeeded(self, job_id: str) -> bool:
        return self._results.get(job_id, False)

    def backoff_sequence(self, n: Optional[int] = None) -> List[float]:
        n = self.MAX_ATTEMPTS - 1 if n is None else n
        return [self.BASE_DELAY * (2 ** i) for i in range(n)]

    # ----------------------------------------------------------------- runner

    def process_job(self, job_id: str, processor: Callable[[Any], Any]) -> bool:
        if job_id not in self._jobs:
            raise KeyError(f"unknown job id: {job_id!r}")
        if not callable(processor):
            raise TypeError("processor must be callable")

        data = self._jobs[job_id]
        self._attempts[job_id] = 0
        self._retry_counts[job_id] = 0
        self._delays[job_id] = []

        for attempt in range(1, self.MAX_ATTEMPTS + 1):
            self._attempts[job_id] = attempt
            try:
                processor(data)
            except Exception:
                if attempt == self.MAX_ATTEMPTS:
                    break
                self._retry_counts[job_id] += 1
                self._delays[job_id].append(
                    self.BASE_DELAY * (2 ** (attempt - 1))
                )
                # backoff is recorded as data, never actually slept
            else:
                self._results[job_id] = True
                return True

        self._results[job_id] = False
        return False

    def retry(self, job_id: str, processor: Callable[[Any], Any]) -> bool:
        """Alias for process_job, for callers that frame it as a retry."""
        return self.process_job(job_id, processor)