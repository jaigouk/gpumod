from typing import Callable, Dict, Any

class JobQueue:
    def __init__(self):
        self.jobs = {}

    def add_job(self, job_id: str, data: Dict[str, Any]):
        self.jobs[job_id] = data

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self.jobs:
            return False

        data = self.jobs[job_id]

        # Initialize delays list if not present in the job data
        if 'delays' not in data:
            data['delays'] = []

        backoff_delays = [1, 2, 4]
        delay_index = 0

        # Attempt 1 (initial) + 3 retries = 4 total attempts
        for attempt in range(4):
            try:
                processor(data)
                return True
            except Exception:
                # If this was the last attempt (index 3), return False
                if attempt == 3:
                    return False

                # Record the delay for the upcoming retry
                data['delays'].append(backoff_delays[delay_index])
                delay_index += 1

        return False