from typing import Callable, Dict, Any

class JobQueue:
    def __init__(self):
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._retry_counts: Dict[str, int] = {}
        self._delays: Dict[str, list] = {}

    def add_job(self, job_id: str, data: Dict[str, Any]) -> None:
        self._jobs[job_id] = data

    def process_job(self, job_id: str, processor: Callable) -> bool:
        backoff_delays = [1, 2, 4]
        for attempt in range(4):
            try:
                data = self._jobs[job_id]
                processor(data)
                return True
            except Exception:
                self._retry_counts[job_id] = attempt + 1
                if attempt < 3:
                    self._delays[job_id] = self._delays.get(job_id, []) + [backoff_delays[attempt]]
                else:
                    return False
        return False