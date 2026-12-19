from typing import Dict, Any, Callable

class JobQueue:
    def __init__(self):
        self.jobs: Dict[str, Dict[str, Any]] = {}

    def add_job(self, job_id: str, data: Dict[str, Any]):
        self.jobs[job_id] = data

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self.jobs:
            return False

        data = self.jobs[job_id]

        # Initialize tracking metadata if not present
        if 'retry_count' not in data:
            data['retry_count'] = 0
        if 'delays' not in data:
            data['delays'] = []

        for attempt in range(4):
            try:
                processor(data)
                return True
            except Exception:
                # Attempt 0 (initial) fails -> Prepare for Retry 1
                # Attempt 1 (retry 1) fails -> Prepare for Retry 2
                # Attempt 2 (retry 2) fails -> Prepare for Retry 3
                if attempt < 3:
                    delay = 2 ** attempt
                    data['delays'].append(delay)

                data['retry_count'] += 1

        return False