from typing import Callable

class JobQueue:
    def __init__(self):
        self.jobs = {}

    def add_job(self, job_id: str, data: dict):
        self.jobs[job_id] = data

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self.jobs:
            return False

        data = self.jobs[job_id]
        # Total attempts = 4 (initial + 3 retries)
        for attempt in range(1, 5):
            try:
                processor(data)
                return True
            except Exception:
                if attempt < 4:
                    # Exponential backoff: 2^(1-1)=1, 2^(2-1)=2, 2^(3-1)=4
                    delay = 2 ** (attempt - 1)
                    data['retry_count'] = attempt
                    data['delay'] = delay
                else:
                    return False
        return False