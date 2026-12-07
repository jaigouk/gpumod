from typing import Any, Callable, Dict, List, Optional


class JobQueue:
    MAX_ATTEMPTS = 4
    BASE_DELAY = 1.0

    def __init__(self) -> None:
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._retry_counts: Dict[str, int] = {}
        self._recorded_delays: Dict[str, List[float]] = {}

    def add_job(self, job_id: str, data: Dict[str, Any]) -> None:
        if not isinstance(data, dict):
            raise TypeError("data must be a dict")
        self._jobs[job_id] = data
        self._retry_counts.setdefault(job_id, 0)
        self._recorded_delays.setdefault(job_id, [])

    def retries(self, job_id: str) -> int:
        return self._retry_counts.get(job_id, 0)

    def recorded_delays(self, job_id: str) -> List[float]:
        return list(self._recorded_delays.get(job_id, []))

    def backoff_delays(self, attempts: int) -> List[float]:
        """Delays for `attempts` failed attempts: 1s, 2s, 4s (exponential)."""
        return [self.BASE_DELAY * (2 ** i) for i in range(max(0, attempts))]

    def process_job(self, job_id: str, processor: Callable[[Dict[str, Any]], Any]) -> bool:
        if job_id not in self._jobs:
            raise KeyError(f"unknown job_id: {job_id}")
        if not callable(processor):
            raise TypeError("processor must be callable")

        data = self._jobs[job_id]
        self._retry_counts.setdefault(job_id, 0)
        delays = self._recorded_delays.setdefault(job_id, [])

        for attempt in range(1, self.MAX_ATTEMPTS + 1):
            try:
                processor(data)
                return True
            except Exception:
                if attempt == self.MAX_ATTEMPTS:
                    self._retry_counts[job_id] += 1
                    return False
                self._retry_counts[job_id] += 1
                delays.append(self.backoff_delays(attempt)[0])
                # No actual sleeping: delays are recorded as data only.

        return False