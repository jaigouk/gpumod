from typing import Callable, Any, Dict, List

class JobQueue:
    def __init__(self):
        self._jobs: Dict[str, Any] = {}
        self._retry_counts: Dict[str, int] = {}
        self._delays: Dict[str, List[float]] = {}

    def add_job(self, job_id: str, data: Any) -> None:
        self._jobs[job_id] = data
        self._retry_counts[job_id] = 0
        self._delays[job_id] = []

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self._jobs:
            return False

        data = self._jobs[job_id]
        self._delays[job_id] = []
        self._retry_counts[job_id] = 0

        for attempt in range(4):
            try:
                processor(data)
                return True
            except Exception:
                self._retry_counts[job_id] = attempt
                if attempt < 3:
                    self._delays[job_id].append(2 ** attempt)
        return False