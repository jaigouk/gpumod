from typing import Any, Callable, Dict, List, Optional


class JobQueue:
    """
    In-memory job queue with retrying job processing.

    Retries use exponential backoff (1s, 2s, 4s) but never actually sleep;
    the delays that *would* have been slept are recorded per job so tests
    can assert on them.
    """

    MAX_ATTEMPTS = 4            # initial attempt + 3 retries
    BACKOFF_DELAYS = (1.0, 2.0, 4.0)

    def __init__(self) -> None:
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._retry_counts: Dict[str, int] = {}
        self._attempts: Dict[str, int] = {}
        self._delays: Dict[str, List[float]] = {}

    # ------------------------------------------------------------------ #
    # Queue management
    # ------------------------------------------------------------------ #
    def add_job(self, job_id: str, data: Dict[str, Any]) -> None:
        self._jobs[job_id] = data
        self._retry_counts.setdefault(job_id, 0)
        self._attempts.setdefault(job_id, 0)
        self._delays.setdefault(job_id, [])

    def get_data(self, job_id: str) -> Optional[Dict[str, Any]]:
        return self._jobs.get(job_id)

    def retry_count(self, job_id: str) -> int:
        """Number of retries performed for this job (0..3)."""
        return self._retry_counts.get(job_id, 0)

    def attempt_count(self, job_id: str) -> int:
        """Number of times the processor was invoked for this job."""
        return self._attempts.get(job_id, 0)

    def recorded_delays(self, job_id: str) -> List[float]:
        """Backoff delays (in seconds) recorded instead of sleeping."""
        return list(self._delays.get(job_id, []))

    def reset(self, job_id: str) -> None:
        self._retry_counts[job_id] = 0
        self._attempts[job_id] = 0
        self._delays[job_id] = []

    # ------------------------------------------------------------------ #
    # Processing
    # ------------------------------------------------------------------ #
    def _backoff(self, job_id: str, delay: float) -> None:
        """Record a backoff delay. No real sleeping happens here."""
        self._delays.setdefault(job_id, []).append(delay)

    def process_job(
        self,
        job_id: str,
        processor: Callable[[Dict[str, Any]], Any],
    ) -> bool:
        if job_id not in self._jobs:
            raise KeyError(f"Unknown job_id: {job_id!r}")

        data = self._jobs[job_id]
        self._retry_counts.setdefault(job_id, 0)
        self._attempts.setdefault(job_id, 0)
        self._delays.setdefault(job_id, [])

        while self._attempts[job_id] < self.MAX_ATTEMPTS:
            self._attempts[job_id] += 1
            try:
                processor(data)
                return True
            except Exception:
                if self._attempts[job_id] >= self.MAX_ATTEMPTS:
                    return False
                self._retry_counts[job_id] += 1
                self._backoff(job_id, self.BACKOFF_DELAYS[self._retry_counts[job_id] - 1])

        return False