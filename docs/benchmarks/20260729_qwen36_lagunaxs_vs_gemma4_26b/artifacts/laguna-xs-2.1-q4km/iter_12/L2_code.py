from typing import Callable
import time

class JobQueue:
    def __init__(self):
        self.jobs = {}

    def add_job(self, job_id: str, data) -> None:
        self.jobs[job_id] = {'data': data, 'backoffs': []}

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self.jobs:
            return False

        entry = self.jobs[job_id]
        data = entry['data']
        backoffs = entry.get('backoffs', [])
        max_attempts = 4

        for attempt in range(max_attempts):
            try:
                processor(data)
                return True
            except Exception as e:
                if attempt < max_attempts - 1:  # Not the last attempt
                    delay = 2 ** attempt
                    backoffs.append(delay)
                    # record the delay for possible future usage (as per problem statement)
                    entry['backoffs'] = backoffs
        return False