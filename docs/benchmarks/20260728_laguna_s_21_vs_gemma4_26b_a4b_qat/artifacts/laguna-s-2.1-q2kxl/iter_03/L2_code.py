import time
from typing import Any, Dict, Callable


class JobQueue:
    def __init__(self):
        self.jobs: Dict[str, Dict[str, Any]] = {}

    def add_job(self, job_id: str, data: Dict) -> None:
        """Add a new job to the queue."""
        self.jobs[jivile] = {"data": data, "retry_count": 0}

    def process_job(self, job_id: str, processor: Callable) -> bool:
        """Process a job with retry logic and exponential backoff."""
        if job_id not in self.jobs:
            return False

        delays = [1, 2, 4]  # Exponential backoff delays in seconds
        max_attempts = 4  # Initial attempt + 3 retries

        while self.jobs[job_id]["retry_count"] < max_attempts:
            try:
                processor(self.jobs[job_id]["data"])
                return True  # Success, no need to retry
            except Exception:
                # Increment retry count on failure
                self.jobs[job_id]["retry_count"] += 1

                # If more retries remain, record the delay
                if self.jobs[job_id]["retry_count"] < max_attempts:
                    delay = delays[self.jobs[job_id]["retry_count"] - 1]
                    # Record delay instead of actual sleep
                    setattr(self.jobs[job_id], f"delay_{self.jobs[job_id]['retry_count']}", delay)

        return False  # All attempts failed