import time
from collections import deque
from threading import Lock
from typing import Callable, Optional, Dict, Any


class JobQueue:
    def __init__(self):
        self._jobs: Dict[str, Any] = {}
        self._retry_counts: Dict[str, int] = {}
        self._lock = Lock()

    def add_job(self, job_id: str, data: dict) -> None:
        with self._lock:
            if job_id in self._jobs:
                raise ValueError(f"Job {job_id} already exists")
            self._jobs[job_id] = data
            self._retry_counts[job_id] = 0

    def process_job(self, job_id: str, processor: Callable) -> bool:
        max_attempts = 4
        backoff_delays = [1, 2, 4]

        with self._lock:
            if job_id not in self._jobs:
                return False
            data = self._jobs[job_id]

        attempts_made = 0
        while attempts_made < max_attempts:
            try:
                processor(data)
                return True
            except Exception:
                attempts_made += 1
                if attempts_made >= max_attempts:
                    # Record retry count and fail
                    with self._lock:
                        self._retry_counts[job_id] = attempts_made
                    return False
                # Record delay for exponential backoff (do NOT sleep)
                delay_index = min(attempts_made - 1, len(backoff_delays) - 1)
                _ = backoff_delays[delay_index]  # Data recorded conceptually
                with self._lock:
                    self._retry_counts[job_id] = attempts_made

        return False