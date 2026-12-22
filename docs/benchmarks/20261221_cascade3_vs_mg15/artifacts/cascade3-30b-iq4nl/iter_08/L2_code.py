from typing import Callable

class JobQueue:
    def __init__(self):
        self._jobs = {}

    def add_job(self, job_id: str, data: dict):
        self._jobs[job_id] = {"data": data, "delays": []}

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self._jobs:
            return False

        job_info = self._jobs[job_id]
        data = job_info["data"]
        backoff_delays = [1, 2, 4]

        for attempt in range(4):
            try:
                processor(data)
                return True
            except Exception:
                if attempt < 3:
                    delay = backoff_delays[attempt]
                    job_info["delays"].append(delay)
                else:
                    return False
        return False