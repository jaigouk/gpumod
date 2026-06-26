from typing import Callable, Dict, List


class JobQueue:
    def __init__(self):
        self._jobs: Dict[str, dict] = {}
        self._retry_counts: Dict[str, int] = {}

    def add_job(self, job_id: str, data: dict) -> None:
        self._jobs[job_id] = data
        self._retry_counts[job_id] = 0

    def process_job(self, job_id: str, processor: Callable) -> bool:
        max_attempts = 4
        backoff_delays = [1, 2, 4]

        for attempt in range(max_attempts):
            try:
                processor(self._jobs[job_id])
                return True
            except Exception:
                if attempt < len(backoff_delays):
                    self._retry_counts[job_id] = attempt + 1
                    if 'retry_delays' not in self._jobs[job_id]:
                        self._jobs[job_id]['retry_delays'] = []
                    self._jobs[job_id]['retry_delays'].append(backoff_delays[attempt])

        return False