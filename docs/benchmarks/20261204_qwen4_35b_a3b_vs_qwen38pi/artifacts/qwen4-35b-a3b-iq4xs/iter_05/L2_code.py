from typing import Any, Callable, Dict, List, Optional

MAX_ATTEMPTS = 4
BACKOFF_SCHEDULE = (1.0, 2.0, 4.0)


class JobQueue:
    """Minimal in-memory job queue with retry/backoff tracking."""

    def __init__(self) -> None:
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._results: Dict[str, Any] = {}
        self._retry_counts: Dict[str, int] = {}
        self._attempts: Dict[str, int] = {}
        self._backoff_delays: Dict[str, List[float]] = {}
        self._errors: Dict[str, BaseException] = {}

    # ------------------------------------------------------------------ setup

    def add_job(self, job_id: str, data: Dict[str, Any]) -> None:
        self._jobs[job_id] = data
        self._retry_counts[job_id] = 0
        self._attempts[job_id] = 0
        self._backoff_delays[job_id] = []
        self._errors.pop(job_id, None)
        self._results.pop(job_id, None)

    # ----------------------------------------------------------- accessors

    def get_data(self, job_id: str) -> Dict[str, Any]:
        return self._jobs[job_id]

    def get_result(self, job_id: str) -> Any:
        return self._results.get(job_id)

    def retry_count(self, job_id: str) -> int:
        return self._retry_counts.get(job_id, 0)

    def attempt_count(self, job_id: str) -> int:
        return self._attempts.get(job_id, 0)

    def backoff_delays(self, job_id: str) -> List[float]:
        return list(self._backoff_delays.get(job_id, []))

    def last_error(self, job_id: str) -> Optional[BaseException]:
        return self._errors.get(job_id)

    # --------------------------------------------------------- retry logic

    def _record_backoff(self, job_id: str, attempt: int) -> float:
        """Record (but never perform) the exponential backoff delay."""
        delay = BACKOFF_SCHEDULE[min(attempt, len(BACKOFF_SCHEDULE) - 1)]
        self._backoff_delays.setdefault(job_id, []).append(delay)
        return delay

    def process_job(self, job_id: str, processor: Callable) -> bool:
        data = self._jobs[job_id]
        self._retry_counts.setdefault(job_id, 0)
        self._attempts.setdefault(job_id, 0)
        self._backoff_delays.setdefault(job_id, [])

        for attempt in range(MAX_ATTEMPTS):          # 1 initial + 3 retries
            self._attempts[job_id] = attempt + 1
            try:
                result = processor(data)
            except Exception as exc:                # noqa: BLE001
                self._errors[job_id] = exc
                if attempt == MAX_ATTEMPTS - 1:
                    return False
                self._record_backoff(job_id, attempt)
                self._retry_counts[job_id] += 1
                continue

            self._errors.pop(job_id, None)
            self._results[job_id] = result
            return True

        return False