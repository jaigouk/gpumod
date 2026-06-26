from typing import Callable, Dict, List

class JobQueue:
    def __init__(self):
        self.jobs: Dict[str, dict] = {}
        self.retry_state: Dict[str, Dict[str, List[int]]] = {}

    def add_job(self, job_id: str, data: dict) -> None:
        self.jobs[job_id] = data

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self.jobs:
            return False

        data = self.jobs[job_id]
        if job_id not in self.retry_state:
            self.retry_state[job_id] = {'delays': []}

        delays = self.retry_state[job_id]['delays']
        max_attempts = 4

        for attempt in range(1, max_attempts + 1):
            try:
                processor(data)
                return True
            except Exception:
                if attempt < max_attempts:
                    delays.append(2 ** (attempt - 1))
        return False