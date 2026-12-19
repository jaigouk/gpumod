from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

__all__ = ["JobQueue"]


class JobQueue:
    """Job queue with retry/backoff bookkeeping (no real sleeping)."""

    MAX_ATTEMPTS = 4          # initial attempt + 3 retries
    BASE_DELAY = 1.0          # seconds: 1, 2, 4

    def __init__(self, sleeper: Optional[Callable[[float], None]] = None) -> None:
        self._jobs: Dict[str, Any] = {}
        self._retry_counts: Dict[str, int] = {}
        self._delays: Dict[str, List[float]] = {}
        self._history: List[Dict[str, Any]] = []
        self._sleeper: Callable[[float], None] = sleeper or (lambda _delay: None)

    # --- jobs -------------------------------------------------------------

    def add_job(self, job_id: str, data: Any) -> None:
        self._jobs[job_id] = data
        self._retry_counts.setdefault(job_id, 0)
        self._delays.setdefault(job_id, [])

    def get_job(self, job_id: str) -> Any:
        if job_id not in self._jobs:
            raise KeyError(f"unknown job: {job_id!r}")
        return self._jobs[job_id]

    # --- retry bookkeeping ------------------------------------------------

    def retry_count(self, job_id: str) -> int:
        return self._retry_counts.get(job_id, 0)

    def recorded_delays(self, job_id: str) -> List[float]:
        return list(self._delays.get(job_id, []))

    @property
    def history(self) -> List[Dict[str, Any]]:
        return list(self._history)

    # --- processing -------------------------------------------------------

    def process_job(self, job_id: str, processor: Callable[[Any], Any]) -> bool:
        data = self.get_job(job_id)

        attempts = 0
        while True:
            attempts += 1
            try:
                result = processor(data)
            except Exception as exc:
                if attempts >= self.MAX_ATTEMPTS:
                    self._retry_counts[job_id] = self.retry_count(job_id) + attempts - 1
                    self._history.append({
                        "job_id": job_id,
                        "attempts": attempts,
                        "retries": attempts - 1,
                        "success": False,
                        "error": repr(exc),
                    })
                    return False
                delay = self.BASE_DELAY * (2 ** (attempts - 1))   # 1.0, 2.0, 4.0
                self._retry_counts[job_id] = self.retry_count(job_id) + 1
                self._delays[job_id].append(delay)
                self._history.append({
                    "job_id": job_id,
                    "attempt": attempts,
                    "retry": attempts,
                    "delay": delay,
                    "error": repr(exc),
                })
                self._sleeper(delay)
            else:
                self._history.append({
                    "job_id": job_id,
                    "attempts": attempts,
                    "retries": attempts - 1,
                    "success": True,
                    "result": result,
                })
                return True