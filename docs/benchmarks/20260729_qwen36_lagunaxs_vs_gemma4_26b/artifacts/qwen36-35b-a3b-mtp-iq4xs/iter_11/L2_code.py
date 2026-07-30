from typing import Callable

class JobQueue:
    def __init__(self):
        self._jobs = {}

    def add_job(self, job_id: str, data: dict):
        self._jobs[job_id] = {
            'data': data,
            'retry_count': 0,
            'delays': []
        }

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self._jobs:
            return False

        job_record = self._jobs[job_id]
        data = job_record['data']

        # 4 attempts: 0, 1, 2, 3
        for attempt in range(4):
            try:
                processor(data)
                return True
            except Exception:
                # If not the last attempt, record delay and prepare for retry
                if attempt < 3:
                    # Exponential backoff: 1s (2^0), 2s (2^1), 4s (2^2)
                    delay = 2 ** attempt
                    job_record['delays'].append(delay)
                    job_record['retry_count'] += 1
                else:
                    # All 4 attempts failed
                    return False
        return False