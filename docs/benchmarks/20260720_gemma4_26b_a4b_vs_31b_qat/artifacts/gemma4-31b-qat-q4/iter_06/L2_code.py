from typing import Callable, Any, Dict, List

class JobQueue:
    def __init__(self):
        self.jobs: Dict[str, Dict[str, Any]] = {}

    def add_job(self, job_id: str, data: Any):
        self.jobs[job_id] = {
            'data': data,
            'retry_count': 0,
            'delays': []
        }

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = self.jobs.get(job_id)
        if job is None:
            return False

        data = job['data']
        for attempt in range(4):
            try:
                processor(data)
                return True
            except Exception:
                job['retry_count'] = attempt + 1
                if attempt < 3:
                    delay = 2**attempt  # 1s, 2s, 4s
                    job['delays'].append(delay)

        return False