from typing import Any, Callable, Dict, List, Optional


class JobQueue:
    """A minimal in-memory job queue with bounded, backoff-aware processing."""

    MAX_ATTEMPTS: int = 4          # initial attempt + 3 retries
    BASE_DELAY: float = 1.0        # seconds; delays are 1, 2, 4

    def __init__(self) -> None:
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._retry_counts: Dict[str, int] = {}
        self._delays: Dict[str, List[float]] = {}
        self._results: Dict[str, bool] = {}

    # ------------------------------------------------------------------ API

    def add_job(self, job_id: str, data: Dict[str, Any]) -> None:
        self._jobs[job_id] = data
        self._retry_counts[job_id] = 0
        self._delays[job_id] = []
        self._results[job_id] = False

    def process_job(self, job_id: str, processor: Callable[[Dict[str, Any]], Any]) -> bool:
        """Run ``processor`` on the job's data, retrying up to MAX_ATTEMPTS times.

        Backoff delays (1s, 2s, 4s) are recorded on the job, never slept.
        Returns True if any attempt succeeded, False if all attempts raised.
        """
        if job_id not in self._jobs:
            raise KeyError(f"unknown job_id: {job_id!r}")

        data = self._jobs[job_id]
        retries = self._retry_counts.setdefault(job_id, 0)
        delays = self._delays.setdefault(job_id, [])
        attempts = 0

        while True:
            attempts += 1
            try:
                processor(data)
            except Exception:
                if attempts >= self.MAX_ATTEMPTS:
                    break
                delays.append(self._backoff(attempts))
                retries += 1
            else:
                self._retry_counts[job_id] = retries
                self._delays[job_id] = delays
                self._results[job_id] = True
                return True

        self._retry_counts[job_id] = retries
        self._delays[job_id] = delays
        self._results[job_id] = False
        return False

    # -------------------------------------------------------- introspection

    def retry_count(self, job_id: str) -> int:
        return self._retry_counts.get(job_id, 0)

    def backoff_delays(self, job_id: str) -> List[float]:
        return list(self._delays.get(job_id, []))

    def succeeded(self, job_id: str) -> Optional[bool]:
        return self._results.get(job_id)

    def job_ids(self) -> List[str]:
        return list(self._jobs)

    # ------------------------------------------------------------- internal

    def _backoff(self, attempt: int) -> float:
        """Exponential backoff after a failed attempt: 1, 2, 4 seconds."""
        return self.BASE_DELAY * (2 ** (attempt - 1))