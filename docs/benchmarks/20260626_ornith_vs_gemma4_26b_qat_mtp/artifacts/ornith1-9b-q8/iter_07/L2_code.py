from typing import Callable, Dict, List

class JobQueue:
    def __init__(self):
        self._jobs: Dict[str, Dict] = {}

    def add_job(self, job_id: str, data: dict) -> None:
        self._jobs[job_id] = {
            'data': data,
            'retries': 0,
            'attempts': 0,
            'delays': []
        }

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self._jobs:
            raise ValueError(f"Job {job_id} not found")

        job = self._jobs[job_id]
        max_attempts = 4
        backoff_delays = [1, 2, 4]

        for attempt in range(max_attempts):
            try:
                processor(job['data'])
                return True
            except Exception:
                job['attempts'] += 1
                if attempt < len(backoff_delays):
                    job['delays'].append(backoff_delays[attempt])
                if attempt < max_attempts - 1:
                    job['retries'] += 1
                    continue
                return False

        return False