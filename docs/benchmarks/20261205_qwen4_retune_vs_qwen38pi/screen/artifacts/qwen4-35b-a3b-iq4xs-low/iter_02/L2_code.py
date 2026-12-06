from typing import Any, Callable, Dict, List, Optional


class JobQueue:
    """A minimal job queue with retry support.

    Retry delays are computed and recorded, but never actually slept.
    """

    MAX_ATTEMPTS = 4          # 1 initial attempt + 3 retries
    BASE_DELAY = 1.0          # seconds; delays are 1.0, 2.0, 4.0

    def __init__(self) -> None:
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._retry_counts: Dict[str, int] = {}
        self._delays: Dict[str, List[float]] = {}
        self._results: Dict[str, bool] = {}

    # ------------------------------------------------------------------ #
    # Queue management
    # ------------------------------------------------------------------ #
    def add_job(self, job_id: str, data: Dict[str, Any]) -> None:
        if not isinstance(data, dict):
            raise TypeError("data must be a dict")
        self._jobs[job_id] = data
        self._retry_counts.setdefault(job_id, 0)
        self._delays.setdefault(job_id, [])
        self._results.pop(job_id, None)

    def get_job(self, job_id: str) -> Dict[str, Any]:
        try:
            return self._jobs[job_id]
        except KeyError:
            raise KeyError(f"unknown job_id: {job_id!r}") from None

    def has_job(self, job_id: str) -> bool:
        return job_id in self._jobs

    def remove_job(self, job_id: str) -> None:
        self._jobs.pop(job_id, None)
        self._retry_counts.pop(job_id, None)
        self._delays.pop(job_id, None)
        self._results.pop(job_id, None)

    # ------------------------------------------------------------------ #
    # Introspection
    # ------------------------------------------------------------------ #
    def retry_count(self, job_id: str) -> int:
        return self._retry_counts.get(job_id, 0)

    def recorded_delays(self, job_id: str) -> List[float]:
        return list(self._delays.get(job_id, []))

    def succeeded(self, job_id: str) -> Optional[bool]:
        return self._results.get(job_id)

    # ------------------------------------------------------------------ #
    # Processing / retrying
    # ------------------------------------------------------------------ #
    @staticmethod
    def _delay_for(retry_index: int, base: float) -> float:
        """Exponential backoff: base * 2 ** retry_index."""
        return base * (2 ** retry_index)

    def process_job(
        self,
        job_id: str,
        processor: Callable[[Dict[str, Any]], Any],
        base_delay: Optional[float] = None,
    ) -> bool:
        data = self.get_job(job_id)
        base = self.BASE_DELAY if base_delay is None else float(base_delay)

        self._retry_counts[job_id] = 0
        self._delays[job_id] = []
        self._results[job_id] = False

        for attempt in range(self.MAX_ATTEMPTS):
            try:
                processor(data)
            except Exception:
                if attempt < self.MAX_ATTEMPTS - 1:
                    delay = self._delay_for(attempt, base)
                    self._delays[job_id].append(delay)
                    self._retry_counts[job_id] += 1
                    # Deliberately no time.sleep() here.
                continue

            self._results[job_id] = True
            return True

        self._results[job_id] = False
        return False

    def retry(self, job_id: str, processor: Callable[[Dict[str, Any]], Any]) -> bool:
        """Alias for process_job — retries a failed job with backoff."""
        return self.process_job(job_id, processor)