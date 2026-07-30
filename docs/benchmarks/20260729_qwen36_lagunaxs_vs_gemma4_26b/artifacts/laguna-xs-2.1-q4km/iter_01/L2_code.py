from collections import defaultdict
import time
import math

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self._retries = defaultdict(int)
        self._delays_for_job = defaultdict(list)

    def add_job(self, job_id: str, data: dict):
        if job_id not in self.jobs:
            self.jobs[job_id] = data

    def process_job(self, job_id: str, processor):
        max_attempts = 4
        current_retries = self._retries[job_id]

        for attempt in range(current_retries + 1, min(current_retries + 4, max_attempts +1)):
            try:
                data = self.jobs.get(job_id)
                processor(data)
                return True
            except Exception:
                if attempt < max_attempts:
                    delay_step = attempt - current_retries -1
                    delay = 2 ** delay_step
                    self._delays_for_job[job_id].append(delay)
                self._retries[job_id] += 1

        return False

    def get_delays(self, job_id: str):
        return self._delays_for_job.get(job_id, [])