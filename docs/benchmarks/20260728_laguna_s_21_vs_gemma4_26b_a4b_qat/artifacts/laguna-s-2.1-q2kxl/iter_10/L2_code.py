import time
from typing import Callable, Dict, Any, Optional


class JobQueue:
    def __init__(self):
        self._jobs: Dict[str, Dict[str, Any]] = {}

    def add_job(self, job_id: str, data: dict) -> None:
        """Register a new job with associated data."""
        if not isinstance(data, dict):
            raise ValueError("Job data must be a dictionary")
        self._jobs[job_id] = {"data": data}

    def process_job(self, job_id: str, processor: Callable) -> bool:
        """Process a job with exponential backoff retries (up to 4 attempts)."""
        if job_id not in self._jobs:
            return False

        job = self._jobs[job_id]
        data = job["data"]

        # Track retry state for this processing cycle
        max_attempts = 4
        backoff_delays = [1, 2, 4]  # Seconds (not slept)

        # Initialize tracking state if not present or reset from previous run
        job["retry_count"] = job.get("retry_count", 0)

        attempt = 0
        while attempt < max_attempts:
            try:
                processor(data)
                # Success - reset retry count and return True
                job["retry_count"] = 0
                return True
            except Exception as e:
                job["retry_count"] = attempt + 1

                if attempt < max_attempts - 1:
                    # Record delay for this retry (do NOT sleep)
                    job[f"delay_{attempt}"] = backoff_delays[attempt] if attempt < len(backoff_delays) else backoff_delays[-1]

                attempt += 1

        # All attempts failed
        job["retry_count"] = max_attempts
        return False

    def get_job_data(self, job_id: str) -> Optional[dict]:
        """Retrieve the data associated with a job."""
        return self._jobs.get(job_id, {}).get("data") if job_id in self._jobs else None