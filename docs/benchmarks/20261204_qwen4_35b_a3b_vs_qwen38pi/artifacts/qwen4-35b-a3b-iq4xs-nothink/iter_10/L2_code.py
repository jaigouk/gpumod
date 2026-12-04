from typing import Any, Callable, Dict, List


class JobQueue:
    def __init__(self) -> None:
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._retry_counts: Dict[str, int] = {}
        self._recorded_delays: Dict[str, List[float]] = {}

    def add_job(self, job_id: str, data: Dict[str, Any]) -> None:
        self._jobs[job_id] = data
        self._retry_counts[job_id] = 0
        self._recorded_delays[job_id] = []

    def get_retry_count(self, job_id: str) -> int:
        return self._retry_counts.get(job_id, 0)

    def get_recorded_delays(self, job_id: str) -> List[float]:
        return list(self._recorded_delays.get(job_id, []))

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self._jobs:
            raise KeyError(f"Job '{job_id}' not found in queue")

        data = self._jobs[job_id]
        max_attempts = 4
        backoff_delays = [1.0, 2.0, 4.0]

        for attempt in range(max_attempts):
            try:
                processor(data)
                return True
            except Exception:
                self._retry_counts[job_id] += 1
                if attempt < max_attempts - 1:
                    delay = backoff_delays[attempt]
                    self._recorded_delays[job_id].append(delay)

        return False