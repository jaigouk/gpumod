from typing import Callable, Dict

class JobQueue:
    def __init__(self):
        self._jobs: Dict[str, dict] = {}
        self._retry_counts: Dict[str, int] = {}
        self._delay_logs: Dict[str, list] = {}

    def add_job(self, job_id: str, data: dict):
        self._jobs[job_id] = data

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self._jobs:
            return False

        data = self._jobs[job_id]
        max_attempts = 4
        backoff = [1, 2, 4]

        for attempt in range(max_attempts):
            try:
                processor(data)
                return True
            except Exception:
                if attempt == max_attempts - 1:
                    return False

                retry_count = self._retry_counts.get(job_id, 0) + 1
                self._retry_counts[job_id] = retry_count

                if job_id not in self._delay_logs:
                    self._delay_logs[job_id] = []

                self._delay_logs[job_id].append({
                    'attempt': attempt + 1,
                    'retry_count': retry_count,
                    'delay': backoff[attempt]
                })

        return False