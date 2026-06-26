from typing import Callable, Dict, Any

class JobQueue:
    def __init__(self):
        self.jobs: Dict[str, dict] = {}
        self.retry_counts: Dict[str, int] = {}

    def add_job(self, job_id: str, data: dict):
        self.jobs[job_id] = data
        self.retry_counts[job_id] = 0

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self.jobs:
            return False

        data = self.jobs[job_id]

        for attempt in range(4):
            try:
                processor(data)
                return True
            except Exception:
                if attempt == 3:
                    break

                self.retry_counts[job_id] += 1
                # Record the delays as data (1s, 2s, 4s)
                # Since we do not actually sleep, we update the data dictionary
                data['retry_count'] = self.retry_counts[job_id]
                data['next_delay'] = 2**(self.retry_counts[job_id] - 1)

        return False