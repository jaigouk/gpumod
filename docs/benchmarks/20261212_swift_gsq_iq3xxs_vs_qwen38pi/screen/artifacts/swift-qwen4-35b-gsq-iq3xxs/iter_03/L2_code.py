from typing import Any, Callable, Dict, List, Optional


class JobQueue:
    """In-memory job queue with retry + recorded exponential backoff."""

    MAX_ATTEMPTS = 4          # 1 initial attempt + 3 retries
    BASE_DELAY = 1.0          # seconds (recorded, never slept)

    def __init__(self) -> None:
        self._jobs: Dict[str, dict] = {}
        self._retry_counts: Dict[str, int] = {}
        self._attempts: Dict[str, int] = {}
        self._delays: Dict[str, List[float]] = {}
        self._errors: Dict[str, List[BaseException]] = {}
        self._results: Dict[str, bool] = {}

    # ------------------------------------------------------------------
    def add_job(self, job_id: str, data: dict) -> None:
        self._jobs[job_id] = data
        self._retry_counts.setdefault(job_id, 0)
        self._attempts.setdefault(job_id, 0)
        self._delays.setdefault(job_id, [])
        self._errors.setdefault(job_id, [])
        self._results.pop(job_id, None)

    # ------------------------------------------------------------------
    def process_job(self, job_id: str, processor: Callable[[dict], Any]) -> bool:
        data = self._jobs[job_id]

        for attempt in range(1, self.MAX_ATTEMPTS + 1):
            self._attempts[job_id] = attempt
            try:
                processor(data)
            except Exception as exc:
                self._errors[job_id].append(exc)
                if attempt == self.MAX_ATTEMPTS:
                    self._results[job_id] = False
                    return False
                self._retry_counts[job_id] += 1
                self._delays[job_id].append(self.BASE_DELAY * (2 ** (attempt - 1)))
            else:
                self._results[job_id] = True
                return True

        self._results[job_id] = False
        return False

    # ------------------------------------------------------------------
    def retry_count(self, job_id: str) -> int:
        return self._retry_counts[job_id]

    def attempts(self, job_id: str) -> int:
        return self._attempts[job_id]

    def backoff_delays(self, job_id: str) -> List[float]:
        return list(self._delays[job_id])

    def succeeded(self, job_id: str) -> bool:
        return self._results.get(job_id, False)