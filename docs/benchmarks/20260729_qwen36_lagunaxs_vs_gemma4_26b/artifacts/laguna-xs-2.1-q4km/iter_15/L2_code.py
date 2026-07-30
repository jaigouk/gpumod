from typing import Callable, Dict, Any

class JobQueue:
    def __init__(self):
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._retry_counts: Dict[str, int] = {}

    def add_job(self, job_id: str, data: Dict[str, Any]) -> None:
        self._jobs[job_id] = data

    def process_job(self, job_id: str, processor: Callable) -> bool:
        data = self._jobs.get(job_id)
        if not data:
            return False

        max_tries = 4
        retries_so_far = 0
        success = False

        for attempt in range(max_tries):
            try:
                processor(data)
                self._retry_counts[job_id] = 0
                return True
            except Exception:
                if attempt < max_tries - 1:
                    exponential_delay = 2 ** retries_so_far
                    # Record the delay for tracking (not stored here as per problem requirement, but could log or store elsewhere)
                retries_so_far += 1

        self._retry_counts[job_id] = retries_so_far
        return False