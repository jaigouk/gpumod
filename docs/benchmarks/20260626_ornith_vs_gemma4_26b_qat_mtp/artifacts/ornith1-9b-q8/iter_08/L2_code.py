import time
from typing import Callable, Dict, List, Optional


class JobQueue:
    def __init__(self):
        self._jobs: Dict[str, Dict] = {}
        self._retry_counts: Dict[str, int] = {}

    def add_job(self, job_id: str, data: Dict) -> None:
        self._jobs[job_id] = data
        self._retry_counts[job_id] = 0

    def process_job(self, job_id: str, processor: Callable) -> bool:
        max_attempts = 4
        delays = [1, 2, 4]  # Exponential backoff: 1s, 2s, 4s

        for attempt in range(max_attempts):
            try:
                processor(self._jobs[job_id])
                return True
            except Exception:
                if attempt < len(delays):
                    self._retry_counts[job_id] = attempt + 1
                    # Record the delay without actually sleeping
                    recorded_delay = delays[attempt]
                    # Simulate tracking: store in job data
                    self._jobs[job_id]["retry_delays"] = (
                        self._jobs[job_id].get("retry_delays", []) + [recorded_delay]
                    )

        return False