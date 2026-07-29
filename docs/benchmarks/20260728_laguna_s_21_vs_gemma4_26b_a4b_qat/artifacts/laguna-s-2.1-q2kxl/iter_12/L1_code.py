from collections import deque
from typing import Dict, Optional

class JobQueue:
    def __init__(self):
        self._queue: deque = deque()  # Stores job_ids in FIFO order
        self._jobs: Dict[str, dict] = {}  # Maps job_id -> data
        self._results: Dict[str, dict] = {}  # Maps job_id -> result

    def add_job(self, job_id: str, data: dict) -> str:
        if job_id in self._jobs:
            raise ValueError(f"Job with id '{job_id}' already exists.")
        self._queue.append(job_id)
        self._jobs[job_id] = data
        return job_id

    def get_result(self, job_id: str) -> Optional[dict]:
        if job_id not in self._jobs and job_id not in self._results:
            raise KeyError(f"No job found with id '{job_id}'.")
        # If the job exists but isn't processed yet, we simulate processing here.
        # In a real system, an external worker would process jobs. For demonstration,
        # we'll process jobs FIFO-style when get_result is called for pending jobs.
        if job_id in self._jobs and job_id not in self._results:
            # Process all jobs up to this one (FIFO)
            while self._queue:
                current_job_id = self._queue.popleft()
                # Simulate processing by storing a result dict derived from data
                # In reality, this would be actual work or computation.
                result = {"processed": True, "original_data": self._jobs[current_job_id]}
                self._results[current_job_id] = result
                if current_job_id == job_id:
                    break
        return self._results.get(job_id)

    # Optional helper to check if a job is completed
    def is_completed(self, job_id: str) -> bool:
        return job_id in self._results