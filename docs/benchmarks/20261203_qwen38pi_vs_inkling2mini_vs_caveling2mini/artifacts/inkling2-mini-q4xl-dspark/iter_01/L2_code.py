from typing import Any, Callable, Dict, List


class JobQueue:
    def __init__(self) -> None:
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self.retry_counts: Dict[str, int] = {}
        self.recorded_delays: Dict[str, List[int]] = {}

    def add_job(self, job_id: str, data: Dict[str, Any]) -> None:
        self._jobs[job_id] = data
        self.retry_counts[job_id] = 0
        self.recorded_delays[job_id] = []

    def process_job(self, job_id: str, processor: Callable) -> bool:
        data = self._jobs[job_id]
        backoff_delays = [1, 2, 4]
        for attempt in range(4):
            try:
                processor(data)
                return True
            except Exception:
                if attempt < 3:
                    self.retry_counts[job_id] = self.retry_counts.get(job_id, 0) + 1
                    self.recorded_delays.setdefault(job_id, []).append(backoff_delays[attempt])
        return False