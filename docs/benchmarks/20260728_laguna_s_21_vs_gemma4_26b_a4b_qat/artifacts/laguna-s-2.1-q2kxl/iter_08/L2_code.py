import time
from collections import deque

class JobQueue:
    def __init__(self):
        self.jobs = {}  # job_id -> data dict
        self.retry_counts = {}  # job_id -> current retry count
        self.backoff_delays = {0: 0, 1: 1, 2: 2, 3: 4}  # attempt number -> delay in seconds

    def add_job(self, job_id: str, data: dict) -> None:
        self.jobs[job_id] = data
        if job_id not in self.retry_counts:
            self.retry_counts[job_id] = 0

    def process_job(self, job_id: str, processor) -> bool:
        if job_id not in self.jobs:
            return False

        max_attempts = 4
        for attempt in range(max_attempts):
            try:
                # Reset retry count for this processing attempt cycle
                self.retry_counts[job_id] = attempt
                processor(self.jobs[job_id])
                return True
            except Exception as e:
                print(f"Attempt {attempt + 1} failed with error: {e}")
                if attempt < max_attempts - 1:
                    # Calculate exponential backoff delay based on attempt number
                    delay = self.backoff_delays.get(attempt, 0)
                    # Record delay as data instead of sleeping
                    print(f"Recording backoff delay of {delay}s")
        return False