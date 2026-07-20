from typing import Callable, Dict, Any

class JobQueue:
    def __init__(self):
        self.jobs = {}

    def add_job(self, job_id: str, data: Dict[str, Any]):
        self.jobs[job_id] = {
            'data': data,
            'retry_count': 0,
            'recorded_delays': []
        }

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = self.jobs.get(job_id)
        if not job:
            return False

        data = job['data']
        max_attempts = 4

        for attempt in range(1, max_attempts + 1):
            try:
                processor(data)
                return True
            except Exception:
                job['retry_count'] = attempt
                if attempt < max_attempts:
                    delay = 2**(attempt - 1)
                    job['recorded_delays'].append(delay)

        return False