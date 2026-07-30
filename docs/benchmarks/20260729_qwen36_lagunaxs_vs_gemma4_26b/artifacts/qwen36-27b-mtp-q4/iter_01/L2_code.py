from typing import Callable, Any, Dict, List

class JobQueue:
    def __init__(self):
        self._jobs: Dict[str, Any] = {}
        self._retry_counts: Dict[str, int] = {}
        self._recorded_delays: Dict[str, List[float]] = {}

    def add_job(self, job_id: str, data: Any) -> None:
        self._jobs[job_id] = data
        self._retry_counts[job_id] = 0
        self._recorded_delays[job_id] = []

    def process_job(self, job_id: str, processor: Callable) -> bool:
        data = self._jobs[job_id]
        max_attempts = 4
        backoff_delays = [1.0, 2.0, 4.0]

        for attempt in range(max_attempts):
            try:
                processor(data)
                self._retry_counts[job_id] = attempt
                return True
            except Exception:
                if attempt < len(backoff_delays):
                    self._recorded_delays[job_id].append(backoff_delays[attempt])
        self._retry_counts[job_id] = max_attempts - 1
        return False