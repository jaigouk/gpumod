from typing import Any, Callable, Dict, List


class JobQueue:
    """A minimal in-memory job queue with retry/backoff bookkeeping."""

    MAX_ATTEMPTS = 4          # 1 initial attempt + 3 retries
    BASE_DELAY = 1.0          # seconds; doubled on every retry

    def __init__(self) -> None:
        self._jobs: Dict[str, dict] = {}
        self._retry_counts: Dict[str, int] = {}
        self._attempts: Dict[str, int] = {}
        self._delays: Dict[str, List[float]] = {}
        self._results: Dict[str, bool] = {}

    # ------------------------------------------------------------------ add

    def add_job(self, job_id: str, data: dict) -> None:
        self._jobs[job_id] = data
        self._retry_counts.setdefault(job_id, 0)
        self._attempts.setdefault(job_id, 0)
        self._delays.setdefault(job_id, [])

    def get_job(self, job_id: str) -> Any:
        return self._jobs.get(job_id)

    # ------------------------------------------------------- introspection

    def retry_count(self, job_id: str) -> int:
        return self._retry_counts.get(job_id, 0)

    def attempt_count(self, job_id: str) -> int:
        return self._attempts.get(job_id, 0)

    def recorded_delays(self, job_id: str) -> List[float]:
        return list(self._delays.get(job_id, ()))

    def result(self, job_id: str) -> Any:
        return self._results.get(job_id)

    # -------------------------------------------------------------- process

    def process_job(self, job_id: str, processor: Callable) -> bool:
        """Run ``processor(data)`` for ``job_id``, retrying on any exception.

        At most MAX_ATTEMPTS (4) total attempts are made. Backoff delays of
        1s, 2s and 4s are computed and recorded rather than slept.
        Returns True if any attempt succeeded, False if all attempts raised.
        """
        if job_id not in self._jobs:
            raise KeyError(f"Unknown job_id: {job_id!r}")

        data = self._jobs[job_id]
        attempt = 0

        while attempt < self.MAX_ATTEMPTS:
            attempt += 1
            self._attempts[job_id] = attempt
            try:
                processor(data)
            except Exception:
                if attempt >= self.MAX_ATTEMPTS:
                    self._results[job_id] = False
                    return False
                delay = self.BASE_DELAY * (2 ** (attempt - 1))
                self._delays[job_id].append(delay)
                self._retry_counts[job_id] += 1
            else:
                self._results[job_id] = True
                return True

        self._results[job_id] = False
        return False

    def retry(self, job_id: str, processor: Callable) -> bool:
        """Alias for process_job: retries a job with exponential backoff."""
        return self.process_job(job_id, processor)