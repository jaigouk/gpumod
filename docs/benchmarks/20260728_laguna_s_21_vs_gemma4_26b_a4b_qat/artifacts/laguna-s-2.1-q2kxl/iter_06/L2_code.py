import time
from collections import deque
from typing import Callable, Dict, Any

class JobQueue:
    def __init__(self):
        self.jobs = {}  # Stores job data and retry info
        self.results = {}
        self.failed_jobs = set()
        self._job_order = deque()

    def add_job(self, job_id: str, data: Dict[str, Any]) -> None:
        if job_id not in self.jobs:
            self._job_order.append(job_id)
        self.jobs[job_id] = {
            'data': data,
            'retry_count': 0,
            'delays': []  # To record exponential backoff delays
        }

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self.jobs:
            return False

        job_info = self.jobs[job_id]
        data = job_info['data']
        max_attempts = 4
        delays = [1, 2, 4]  # Exponential backoff delays (seconds)

        for attempt in range(max_attempts):
            try:
                result = processor(data)
                self.results[job_id] = result
                job_info['retry_count'] = attempt
                return True
            except Exception as e:
                if attempt < max_attempts - 1:
                    delay_index = min(attempt, len(delays) - 1)
                    job_info['delays'].append(delays[delay_index])
                    # Do not actually sleep
                    job_info['retry_count'] = attempt + 1
                else:
                    # Final attempt failed
                    self.failed_jobs.add(job_id)

        return False

    def get_next_job(self):
        if self._job_order:
            job_id = self._job_order.popleft()
            return job_id, self.jobs[job.get('data', None)
        return None, None

    def complete_job(self, job_id: str, result: Any) -> bool:
        if job_id in self.results:
            return False
        self.results[job_id] = result
        return True