from typing import Callable

class JobQueue:
    def __init__(self):
        self._jobs: dict[str, dict] = {}

    def add_job(self, job_id: str, data: dict) -> None:
        self._jobs[job_id] = {
            "data": data,
            "retry_count": 0,
            "delays": [],
        }

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self._jobs:
            return False

        job = self._jobs[job_id]
        data = job["data"]
        delays = job["delays"]
        max_attempts = 4

        for attempt in range(max_attempts):
            try:
                processor(data)
                return True
            except Exception:
                if attempt < max_attempts - 1:
                    delay = 2 ** attempt
                    delays.append(delay)
                    job["retry_count"] = attempt + 1

        return False