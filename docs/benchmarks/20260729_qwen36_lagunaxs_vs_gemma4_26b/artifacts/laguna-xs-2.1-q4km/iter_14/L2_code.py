from typing import Callable
class JobQueue:
    def __init__(self):
        self._jobs = {}
        self._retry_tracking = {}
    def add_job(self, job_id: str, data: dict) -> None:
        self._jobs[job_id] = data
    def process_job(self, job_id: str, processor: Callable[[dict], None]) -> bool:
        data = self._jobs.get(job_id)
        if data is None:
            return False
        for attempt in range(4):
            try:
                processor(data)
                return True
            except Exception:
                if attempt < 3:
                    delay = 2 ** attempt
                    if job_id not in self._retry_tracking:
                        self._retry_tracking[job_id] = []
                    self._retry_tracking[job_id].append(delay)
        return False