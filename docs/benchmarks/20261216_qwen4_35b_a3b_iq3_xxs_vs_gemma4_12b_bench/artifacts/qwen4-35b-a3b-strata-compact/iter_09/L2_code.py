from typing import Any, Callable, Dict, List, Tuple


class JobQueue:
    """A minimal job queue with retry semantics and recorded backoff delays."""

    MAX_ATTEMPTS = 4          # 1 initial attempt + 3 retries
    BASE_DELAY = 1.0          # seconds; backoff is BASE_DELAY * 2**(retry_index)

    def __init__(self) -> None:
        self._jobs: Dict[str, Any] = {}
        self._retry_counts: Dict[str, int] = {}
        self._delays: Dict[str, List[float]] = {}
        self._outcomes: Dict[str, bool] = {}

    # ------------------------------------------------------------------ #
    # Queue management
    # ------------------------------------------------------------------ #
    def add_job(self, job_id: str, data: Any) -> None:
        if job_id in self._jobs:
            raise KeyError(f"job already exists: {job_id}")
        self._jobs[job_id] = data
        self._retry_counts[job_id] = 0
        self._delays[job_id] = []
        self._outcomes[job_id] = None

    def get_job(self, job_id: str) -> Any:
        return self._jobs[job_id]  # raises KeyError if unknown

    def retry_count(self, job_id: str) -> int:
        """Number of retries performed so far for this job (0 == no retries)."""
        return self._retry_counts.get(job_id, 0)

    def recorded_delays(self, job_id: str) -> Tuple[float, ...]:
        """Exponential backoff delays that would have been slept, in order."""
        return tuple(self._delays.get(job_id, ()))

    def outcome(self, job_id: str):
        return self._outcomes.get(job_id)

    # ------------------------------------------------------------------ #
    # Processing
    # ------------------------------------------------------------------ #
    def _backoff_delay(self, retry_index: int) -> float:
        """Delay after the (retry_index + 1)-th failed attempt: 1, 2, 4 s."""
        return self.BASE_DELAY * (2 ** retry_index)

    def process_job(self, job_id: str, processor: Callable[[Any], Any]) -> bool:
        """
        Run `processor(data)` for the job stored under `job_id`.

        On any exception the call is retried, for up to MAX_ATTEMPTS attempts
        in total. Backoff delays are computed and recorded as data, never slept.

        Returns True on the first successful attempt, False if every attempt
        raised.
        """
        if job_id not in self._jobs:
            raise KeyError(f"unknown job: {job_id}")

        data = self._jobs[job_id]
        delays = self._delays.setdefault(job_id, [])
        delays.clear()

        for attempt in range(1, self.MAX_ATTEMPTS + 1):
            self._retry_counts[job_id] = attempt - 1
            try:
                processor(data)
            except Exception:
                if attempt >= self.MAX_ATTEMPTS:
                    break
                delays.append(self._backoff_delay(attempt - 1))
                continue
            else:
                self._outcomes[job_id] = True
                return True

        self._retry_counts[job_id] = self.MAX_ATTEMPTS - 1
        self._outcomes[job_id] = False
        return False