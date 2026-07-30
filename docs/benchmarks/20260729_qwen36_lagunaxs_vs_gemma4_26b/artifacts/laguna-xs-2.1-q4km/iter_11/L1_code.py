from collections import deque

class JobQueue:
    def __init__(self):
        self._queue = deque()  # Stores job_ids in FIFO order
        self._jobs = {}        # Maps job_id to its data/ results

    def add_job(self, job_id: str, data: dict) -> str:
        if job_id in self._jobs:
            raise ValueError(f"Job with ID '{job_id}' already exists.")
        self._queue.append(job_id)
        self._jobs[job_id] = {'data': data, 'result': None}
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        job = self._jobs.get(job_id)
        if not job:
            return None
        return job['result']