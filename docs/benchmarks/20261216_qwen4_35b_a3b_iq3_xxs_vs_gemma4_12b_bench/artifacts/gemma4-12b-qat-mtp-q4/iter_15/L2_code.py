from typing import Callable, Dict, Any

class JobQueue:
    def __init__(self):
        self.jobs: Dict[str, Dict[str, Any]] = {}

    def add_job(self, job_id: str, data: Dict[str, Any]):
        self.jobs[job_id] = data

    def process_job(self, job_id: str, processor: Callable) -> bool:
        data = self.jobs.get(job_id)
        if data is None:
            return False

        delays = [1, 2, 4]

        for i in range(4):
            try:
                processor(data)
                return True
            except Exception:
                if i < 3:
                    data['retry_count'] = i + 1
                    data['delay'] = delays[i]
                else:
                    data['retry_count'] = 4
                    data['delay'] = None

        return False