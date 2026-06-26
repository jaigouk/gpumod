from typing import Callable

class JobQueue:
    def __init__(self):
        self.jobs = {}

    def add_job(self, job_id: str, data: dict):
        self.jobs[job_id] = data

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self.jobs:
            raise KeyError(f"Job {job_id} not found")

        data = self.jobs[job_id]
        delays = []
        max_attempts = 4
        base_delay = 1.0

        for attempt in range(max_attempts):
            try:
                processor(data)
                return True
            except Exception:
                if attempt < max_attempts - 1:
                    delay = base_delay * (2 ** attempt)
                    delays.append(delay)
                    data['retry_count'] = attempt + 1
                    data['delays'] = delays
                else:
                    data['retry_count'] = max_attempts
                    data['delays'] = delays

        return False