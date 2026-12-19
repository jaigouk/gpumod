from typing import Callable, Dict, Any

class JobQueue:
    def __init__(self):
        self.jobs: Dict[str, Dict[str, Any]] = {}

    def add_job(self, job_id: str, data: Dict[str, Any]):
        self.jobs[job_id] = data

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self.jobs:
            return False

        data = self.jobs[job_id]
        if 'attempts' not in data:
            data['attempts'] = 0

        max_attempts = 4
        for _ in range(max_attempts):
            try:
                processor(data)
                return True
            except Exception:
                data['attempts'] += 1
                if data['attempts'] < max_attempts:
                    # Exponential backoff: 2^0=1, 2^1=2, 2^2=4
                    delay = 2 ** (data['attempts'] - 1)
                    data['delay'] = delay
                else:
                    data['delay'] = None

        return False