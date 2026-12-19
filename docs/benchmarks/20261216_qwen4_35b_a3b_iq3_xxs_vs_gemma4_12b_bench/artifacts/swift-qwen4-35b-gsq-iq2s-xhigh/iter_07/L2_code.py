from typing import Callable, Dict, List


class JobQueue:
    MAX_ATTEMPTS = 4          # initial attempt + 3 retries
    BASE_DELAY = 1.0          # seconds (recorded, never slept)

    def __init__(self) -> None:
        self._jobs: Dict[str, dict] = {}
        self._retry_counts: Dict[str, int] = {}
        self._backoffs: Dict[str, List[float]] = {}
        self._last_result: Dict[str, bool] = {}

    def add_job(self, job_id: str, data: dict) -> None:
        self._jobs[job_id] = dict(data)
        self._retry_counts.setdefault(job_id, 0)
        self._backoffs.setdefault(job_id, [])

    def process_job(self, job_id: str, processor: Callable) -> bool:
        data = self._jobs[job_id]
        attempts = 0

        while True:
            try:
                processor(data)
            except Exception:
                attempts += 1
                self._retry_counts[job_id] += 1
                if attempts >= self.MAX_ATTEMPTS:
                    self._last_result[job_id] = False
                    return False
                delay = self.BASE_DELAY * (2 ** (attempts - 1))   # 1, 2, 4
                self._backoffs[job_id].append(delay)              # recorded, not slept
            else:
                self._last_result[job_id] = True
                return True

    def retry_count(self, job_id: str) -> int:
        return self._retry_counts.get(job_id, 0)

    def backoff_history(self, job_id: str) -> List[float]:
        return list(self._backoffs.get(job_id, []))

    def last_result(self, job_id: str) -> bool:
        return self._last_result.get(job_id, False)