from typing import Callable

class JobQueue:
    def __init__(self):
        self.jobs = {}

    def add_job(self, job_id: str, data: dict):
        self.jobs[job_id] = data

    def process_job(self, job_id: str, processor: Callable) -> bool:
        data = self.jobs[job_id]
        for attempt in range(1, 5):
            try:
                processor(data)
                return True
            except Exception:
                if attempt == 4:
                    return False
                delay = 2 ** (attempt - 2)
                data.setdefault('delays', []).append(delay)
                data['retry_count'] = data.get('retry_count', 0) + 1