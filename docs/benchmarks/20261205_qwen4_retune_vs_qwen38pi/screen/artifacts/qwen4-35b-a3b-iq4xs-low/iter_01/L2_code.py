from typing import Any, Callable, Dict, List, Optional


class JobQueue:
    """Minimal queue with retry support.

    Standard library only. Retries are recorded, never actually slept.
    """

    MAX_ATTEMPTS = 4  # initial attempt + 3 retries
    BASE_DELAY = 1.0  # seconds, used for exponential backoff

    def __init__(self) -> None:
        self._jobs: Dict[str, Any] = {}
        self._retry_counts: Dict[str, int] = {}
        self._delays: Dict[str, List[float]] = {}
        self._results: Dict[str, bool] = {}

    # -- queue API -------------------------------------------------------

    def add_job(self, job_id: str, data: Any) -> None:
        self._jobs[job_id] = data
        self._retry_counts.setdefault(job_id, 0)
        self._delays.setdefault(job_id, [])
        self._results.setdefault(job_id, False)

    def get_data(self, job_id: str) -> Any:
        return self._jobs[job_id]

    # -- processing ------------------------------------------------------

    def process_job(self, job_id: str, processor: Callable[[Any], Any]) -> bool:
        if job_id not in self._jobs:
            raise KeyError(f"unknown job_id: {job_id!r}")

        data = self._jobs[job_id]
        retry_count = self._retry_counts.get(job_id, 0)
        delays = self._delays.setdefault(job_id, [])

        attempt = 0
        while attempt < self.MAX_ATTEMPTS:
            try:
                processor(data)
            except Exception:
                attempt += 1
                retries_used = attempt - 1  # attempts remaining after this one

                if retries_used >= self.MAX_ATTEMPTS - 1:
                    # No attempts left; do not schedule another delay.
                    break

                delay = self.BASE_DELAY * (2 ** retries_used)
                delays.append(delay)
                self._record_delay(delay)  # recorded, not slept
            else:
                self._retry_counts[job_id] = retry_count + attempt
                self._results[job_id] = True
                return True

        self._retry_counts[job_id] = retry_count + self.MAX_ATTEMPTS
        self._results[job_id] = False
        return False

    def _record_delay(self, delay: float) -> None:
        """Hook for actually sleeping, if ever desired."""
        return None

    # -- introspection ---------------------------------------------------

    def retry_count(self, job_id: str) -> int:
        return self._retry_counts.get(job_id, 0)

    def recorded_delays(self, job_id: str) -> List[float]:
        return list(self._delays.get(job_id, []))

    def last_result(self, job_id: str) -> bool:
        return self._results.get(job_id, False)