from typing import Callable

class JobQueue:
    def __init__(self):
        self.jobs: dict[str, dict] = {}

    def add_job(self, job_id: str, data: dict):
        self.jobs[job_id] = data

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job_data = self.jobs.get(job_id)
        if job_data is None:
            return False

        job_data.setdefault('delays', [])
        job_data.setdefault('retry_count', 0)

        backoff_delays = [1, 2, 4]

        for attempt in range(4):
            try:
                processor(job_data)
                return True
            except Exception:
                if attempt < 3:
                    job_data['delays'].append(backoff_delays[attempt])
                    job_data['retry_count'] = attempt + 1
                else:
                    job_data['retry_count'] = 3

        return False