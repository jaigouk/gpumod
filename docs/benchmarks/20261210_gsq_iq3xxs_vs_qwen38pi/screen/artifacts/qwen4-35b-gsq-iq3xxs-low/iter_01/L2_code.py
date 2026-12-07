from typing import Callable, Dict, List


class JobQueue:
    """
    In-memory job queue.

    Each job is a dict registered via add_job(). Jobs are executed via
    process_job(), which retries failing processors up to MAX_ATTEMPTS times
    using exponential backoff. Backoff delays are recorded as data instead of
    actually sleeping.
    """

    MAX_ATTEMPTS = 4          # 1 initial attempt + 3 retries
    BACKOFF_BASE = 1.0        # delays: 1.0s, 2.0s, 4.0s

    def __init__(self) -> None:
        self._jobs: Dict[str, dict] = {}
        self._retry_counts: Dict[str, int] = {}
        self._backoff_delays: Dict[str, List[float]] = {}
        self._results: Dict[str, bool] = {}

    # ------------------------------------------------------------------
    # Registration
    # ------------------------------------------------------------------
    def add_job(self, job_id: str, data: dict) -> None:
        if not isinstance(data, dict):
            raise TypeError("data must be a dict")
        self._jobs[job_id] = data
        self._retry_counts[job_id] = 0
        self._backoff_delays[job_id] = []
        self._results.pop(job_id, None)

    # ------------------------------------------------------------------
    # Processing
    # ------------------------------------------------------------------
    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self._jobs:
            raise KeyError("unknown job_id: %r" % (job_id,))

        data = self._jobs[job_id]
        self._retry_counts.setdefault(job_id, 0)
        delays = self._backoff_delays.setdefault(job_id, [])

        attempt = 0
        while attempt < self.MAX_ATTEMPTS:
            attempt += 1
            try:
                processor(data)
            except Exception:
                if attempt >= self.MAX_ATTEMPTS:
                    self._retry_counts[job_id] = attempt - 1
                    self._results[job_id] = False
                    return False
                # exponential backoff: 1s, 2s, 4s
                delay = self.BACKOFF_BASE * (2 ** (attempt - 1))
                delays.append(delay)
                self._retry_counts[job_id] = attempt - 1
                self._record_delay(job_id, delay)   # no real sleep
            else:
                self._retry_counts[job_id] = attempt - 1
                self._results[job_id] = True
                return True

        self._results[job_id] = False
        return False

    # ------------------------------------------------------------------
    # Backoff hook (deliberately does not block)
    # ------------------------------------------------------------------
    def _record_delay(self, job_id: str, delay: float) -> None:
        """Record the intended backoff delay without sleeping."""
        return None

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------
    def get_data(self, job_id: str) -> dict:
        return self._jobs[job_id]

    def retry_count(self, job_id: str) -> int:
        return self._retry_counts.get(job_id, 0)

    def backoff_delays(self, job_id: str) -> List[float]:
        return list(self._backoff_delays.get(job_id, []))

    def result(self, job_id: str):
        return self._results.get(job_id)

    def job_ids(self) -> List[str]:
        return list(self._jobs)