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

        data.setdefault('_delays', [])
        data.setdefault('_retry_count', 0)

        backoff_delays = [1, 2, 4]

        for attempt in range(4):
            try:
                processor(data)
                return True
            except Exception:
                if attempt < 3:
                    data['_delays'].append(backoff_delays[attempt])
                    data['_retry_count'] = attempt + 1
                else:
                    return False
        return False