from typing import Callable

class JobQueue:
    def __init__(self):
        self.jobs = {}

    def add_job(self, job_id: str, data: dict):
        self.jobs[job_id] = data

    def process_job(self, job_id: str, processor: Callable) -> bool:
        data = self.jobs.get(job_id)
        if data is None:
            return False

        for attempt in range(1, 5):
            try:
                processor(data)
                return True
            except Exception:
                if attempt < 4:
                    delay = 2 ** (attempt - 1)
                    data.setdefault('delays', []).append(delay)
                    data['retry_count'] = attempt - 1
                else:
                    data['retry_count'] = 3
        return False