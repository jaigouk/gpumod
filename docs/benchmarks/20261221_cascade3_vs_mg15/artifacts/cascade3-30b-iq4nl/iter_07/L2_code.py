from typing import Callable

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.delay_log = {}

    def add_job(self, job_id: str, data: dict):
        self.jobs[job_id] = data

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self.jobs:
            return False

        data = self.jobs[job_id]
        delays = [1, 2, 4]
        attempt = 0

        while attempt < 4:
            try:
                processor(data)
                return True
            except Exception:
                if attempt == 3:
                    return False

                if job_id not in self.delay_log:
                    self.delay_log[job_id] = []
                self.delay_log[job_id].append(delays[attempt])
                attempt += 1