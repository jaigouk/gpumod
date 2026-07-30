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

        # Initialize tracking fields if they don't exist
        if 'retry_count' not in data:
            data['retry_count'] = 0
        if 'delays' not in data:
            data['delays'] = []

        # Attempt 1 to 4 (Initial + 3 retries)
        for attempt in range(1, 5):
            try:
                processor(data)
                return True
            except Exception:
                # If we are here, the processor raised an exception.
                if attempt < 4:
                    # Exponential backoff: 1s, 2s, 4s
                    # attempt 1 failed -> delay 1 (2^0)
                    # attempt 2 failed -> delay 2 (2^1)
                    # attempt 3 failed -> delay 4 (2^2)
                    delay = 2 ** (attempt - 1)
                    data['delays'].append(delay)
                    data['retry_count'] += 1
                else:
                    # This was the 4th and final attempt
                    data['retry_count'] += 1

        return False