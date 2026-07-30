from collections import deque

class JobQueue:
    def __init__(self):
        self._jobs = deque()
        self._results = {}

    def add_job(self, job_id: str, data: dict) -> str:
        if job_id in self._results:
            raise ValueError(f"Job ID '{job_id}' already exists.")
        self._jobs.append((job_id, data))
        self._results[job_id] = None
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        return self._results.get(job_id)