import time
from typing import Any, Callable, Dict, List, Optional


class JobQueue:
    MAX_ATTEMPTS = 4
    BASE_DELAY = 1.0

    def __init__(self) -> None:
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._retry_count: Dict[str, int] = {}
        self._delays: Dict[str, List[float]] = {}
        self._status: Dict[str, bool] = {}
        self._history: List[Dict[str, Any]] = []

    def add_job(self, job_id: str, data: Dict[str, Any]) -> None:
        self._jobs[job_id] = dict(data)
        self._retry_count[job_id] = 0
        self._delays[job_id] = []
        self._status[job_id] = False

    def get_job(self, job_id: str) -> Dict[str, Any]:
        return dict(self._jobs[job_id])

    def retry_count(self, job_id: str) -> int:
        return self._retry_count.get(job_id, 0)

    def backoff_delays(self, job_id: str) -> List[float]:
        return list(self._delays.get(job_id, []))

    def _sleep(self, seconds: float) -> None:
        time.sleep(seconds)

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self._jobs:
            raise KeyError(f"unknown job_id: {job_id}")

        data = self._jobs[job_id]
        success = False

        for attempt in range(self.MAX_ATTEMPTS):
            try:
                processor(data)
            except Exception:
                if attempt < self.MAX_ATTEMPTS - 1:
                    delay = self.BASE_DELAY * (2 ** attempt)
                    self._retry_count[job_id] += 1
                    self._delays[job_id].append(delay)
                    self._history.append(
                        {"job_id": job_id, "attempt": attempt + 1,
                         "delay": delay, "outcome": "retry"}
                    )
                    self._sleep(delay)
                    continue
                self._retry_count[job_id] += 1
                self._history.append(
                    {"job_id": job_id, "attempt": attempt + 1,
                     "delay": 0.0, "outcome": "failed"}
                )
            else:
                success = True
                self._history.append(
                    {"job_id": job_id, "attempt": attempt + 1,
                     "delay": 0.0, "outcome": "success"}
                )
                break

        self._status[job_id] = success
        return success