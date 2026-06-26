from typing import Callable, Dict, List

class JobQueue:
    def __init__(self):
        self._jobs: Dict[str, dict] = {}
        self._retry_counts: Dict[str, int] = {}
        self._delays: Dict[str, List[float]] = {}

    def add_job(self, job_id: str, data: dict):
        self._jobs[job_id] = data
        self._retry_counts[job_id] = 0
        self._delays[job_id] = []

    def process_job(self, job_id: str, processor: Callable) -> bool:
        data = self._jobs.get(job_id)
        if data is None:
            return False

        backoff_delays = [1, 2, 4]
        for attempt in range(4):
            try:
                processor(data)
                return True
            except Exception:
                self._retry_counts[job_id] = attempt + 1
                if attempt < 3:
                    self._delays[job_id].append(backoff_delays[attempt])
        return False