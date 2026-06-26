import time as _time
from typing import Callable, Dict


class JobQueue:
    def __init__(self):
        self._jobs: Dict[str, dict] = {}
        self._retry_counts: Dict[str, int] = {}

    def add_job(self, job_id: str, data: dict) -> None:
        self._jobs[job_id] = data
        self._retry_counts[job_id] = 0

    def process_job(self, job_id: str, processor: Callable) -> bool:
        delays = [1, 2, 4]
        max_attempts = 4

        for attempt in range(max_attempts):
            if attempt > 0:
                self._retry_counts[job_id] = attempt
                try:
                    _time.sleep(delays[attempt - 1])
                except Exception:
                    pass

            try:
                processor(self._jobs[job_id])
                return True
            except Exception:
                if attempt == max_attempts - 1:
                    return False

        return False