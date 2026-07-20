from typing import Callable, Any, Dict

class JobQueue:
    def __init__(self):
        self.jobs: Dict[str, Dict[str, Any]] = {}

    def add_job(self, job_id: str, data: Any):
        self.jobs[job_id] = {
            'data': data,
            'retries': 0,
            'delays': []
        }

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self.jobs:
            return False

        job = self.jobs[job_id]
        data = job['data']

        while job['retries'] < 4:
            try:
                processor(data)
                return True
            except Exception:
                job['retries'] += 1
                if job['retries'] < 4:
                    # Exponential backoff: 1s, 2s, 4s
                    delay = 2 ** (job['retries'] - 1)
                    job['delays'].append(delay)

        return False