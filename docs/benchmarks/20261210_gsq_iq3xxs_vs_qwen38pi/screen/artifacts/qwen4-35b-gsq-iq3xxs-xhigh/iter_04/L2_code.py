from typing import Any, Callable, Dict, List, Optional

MAX_ATTEMPTS = 4  # 1 initial attempt + 3 retries
BASE_BACKOFF_SECONDS = 1.0  # delays: 1, 2, 4


class JobQueue:
    """Minimal FIFO-ish job store with retrying execution."""

    def __init__(self) -> None:
        self._jobs: Dict[str, dict] = {}
        self._attempts: Dict[str, int] = {}       # attempts made for a job
        self._retry_counts: Dict[str, int] = {}   # failed attempts (retries)
        self._backoffs: Dict[str, List[float]] = {}  # recorded (not slept) delays
        self._succeeded: Dict[str, bool] = {}
        self._last_error: Dict[str, Optional[BaseException]] = {}

    # ------------------------------------------------------------------ #
    # Queue basics
    # ------------------------------------------------------------------ #
    def add_job(self, job_id: str, data: dict) -> None:
        self._jobs[job_id] = data

    def get_job(self, job_id: str) -> dict:
        return self._jobs[job_id]

    def pending(self) -> List[str]:
        return [jid for jid in self._jobs if jid not in self._succeeded]

    # ------------------------------------------------------------------ #
    # Retry logic
    # ------------------------------------------------------------------ #
    @staticmethod
    def _backoff_delay(attempt_index: int) -> float:
        """Exponential backoff for a failed attempt: 1.0, 2.0, 4.0 seconds."""
        return BASE_BACKOFF_SECONDS * (2 ** attempt_index)

    def process_job(self, job_id: str, processor: Callable[[dict], Any]) -> bool:
        """
        Run `processor(data)` for `job_id`, retrying on any exception.

        Makes at most MAX_ATTEMPTS (4) total attempts. Backoff delays are
        computed and recorded as data, never actually slept.

        Returns True if any attempt succeeds, False if all attempts raise.
        """
        if job_id not in self._jobs:
            raise KeyError(f"no such job: {job_id!r}")
        if not callable(processor):
            raise TypeError("processor must be callable")

        data = self._jobs[job_id]

        self._attempts[job_id] = 0
        self._retry_counts[job_id] = 0
        self._backoffs[job_id] = []
        self._last_error[job_id] = None

        for attempt in range(1, MAX_ATTEMPTS + 1):
            self._attempts[job_id] = attempt
            try:
                processor(data)
            except Exception as exc:  # noqa: BLE001 - any failure triggers a retry
                self._last_error[job_id] = exc
                self._retry_counts[job_id] = attempt - 1
                if attempt < MAX_ATTEMPTS:
                    self._backoffs[job_id].append(self._backoff_delay(attempt - 1))
                continue
            else:
                self._retry_counts[job_id] = attempt - 1
                self._succeeded[job_id] = True
                self._last_error[job_id] = None
                return True

        self._succeeded[job_id] = False
        return False

    # ------------------------------------------------------------------ #
    # Introspection helpers
    # ------------------------------------------------------------------ #
    def retry_count(self, job_id: str) -> int:
        return self._retry_counts.get(job_id, 0)

    def attempt_count(self, job_id: str) -> int:
        return self._attempts.get(job_id, 0)

    def backoff_delays(self, job_id: str) -> List[float]:
        return list(self._backoffs.get(job_id, []))

    def last_error(self, job_id: str) -> Optional[BaseException]:
        return self._last_error.get(job_id)

    def succeeded(self, job_id: str) -> Optional[bool]:
        return self._succeeded.get(job_id)