from typing import Callable, Dict, List

class JobQueue:
    def __init__(self):
        self._jobs: Dict[str, Dict] = {}
        self._retry_counts: Dict[str, int] = {}
        self._delays: Dict[str, List[float]] = {}

    def add_job(self, job_id: str, data: dict) -> None:
        self._jobs[job_id] = data
        self._retry_counts[job_id] = 0
        self._delays[job_id] = []

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self._jobs:
            return False

        self._retry_counts[job_id] = 0
        self._delays[job_id] = []

        data = self._jobs[job_id]
        max_attempts = 4

        for attempt in range(max_attempts):
            try:
                processor(data)
                return True
            except Exception:
                self._retry_counts[job_id] += 1
                if attempt < max_attempts - 1:
                    self._delays[job_id].append(2 ** attempt)

        return False