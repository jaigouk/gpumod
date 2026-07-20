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

        backoff_schedule = [1, 2, 4]
        max_attempts = 4

        for attempt in range(max_attempts):
            try:
                processor(data)
                return True
            except Exception:
                # If we have retries remaining (attempt 0, 1, or 2)
                if attempt < max_attempts - 1:
                    delay = backoff_schedule[attempt]
                    data['delay'] = delay
                    data['retry_count'] = attempt + 1
                else:
                    return False
        return False