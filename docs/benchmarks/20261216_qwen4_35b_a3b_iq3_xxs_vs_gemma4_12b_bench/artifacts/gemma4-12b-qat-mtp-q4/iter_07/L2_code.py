from typing import Callable, Dict, Any

class JobQueue:
    def __init__(self):
        self.jobs: Dict[str, Dict[str, Any]] = {}

    def add_job(self, job_id: str, data: Dict[str, Any]):
        self.jobs[job_id] = data

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self.jobs:
            return False

        job_data = self.jobs[job_id]
        delays = [1, 2, 4]

        for attempt_idx in range(4):
            try:
                processor(job_data)
                return True
            except Exception:
                job_data['retry_count'] = attempt_idx + 1
                if attempt_idx < len(delays):
                    job_data['next_delay'] = delays[attempt_idx]
                else:
                    job_data['next_delay'] = None

        return False