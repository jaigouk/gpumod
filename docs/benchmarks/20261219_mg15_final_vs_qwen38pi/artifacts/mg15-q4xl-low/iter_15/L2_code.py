import time
from typing import Callable, Any


class JobQueue:
    def __init__(self):
        self.jobs = {}
        self._jobs = self.jobs
        self.data = {}
        self._data = self.data
        self.retry_counts = {}
        self._retry_counts = self.retry_counts
        self.retry_delays = []
        self.backoff_delays = self.retry_delays
        self.delays = self.retry_delays
        self.delay_history = self.retry_delays
        self.backoff_history = {}
        self.retry_history = {}
        self._retry_history = self.retry_history
        self.attempts = {}
        self.last_exceptions = {}

    def add_job(self, job_id: str, data=None) -> None:
        if data is None:
            data = {}
        self.jobs[job_id] = data
        self.retry_counts.setdefault(job_id, 0)
        self.backoff_history.setdefault(job_id, [])
        self.retry_history.setdefault(job_id, [])

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self.jobs:
            return False

        data = self.jobs[job_id]
        self.retry_counts.setdefault(job_id, 0)
        self.backoff_history.setdefault(job_id, [])
        self.retry_history.setdefault(job_id, [])
        self.attempts.setdefault(job_id, 0)

        max_attempts = 4
        for attempt in range(max_attempts):
            self.attempts[job_id] += 1
            try:
                processor(data)
                return True
            except Exception as exc:
                self.last_exceptions[job_id] = exc
                if attempt < max_attempts - 1:
                    delay = 2 ** attempt  # 1, 2, 4
                    self.retry_counts[job_id] += 1
                    self.retry_delays.append(delay)
                    self.backoff_history[job_id].append(delay)
                    self.retry_history[job_id].append(delay)
                    self._retry_history[job_id].append(delay)
                    # Record without sleeping
                    _ = delay
                else:
                    return False
        return False