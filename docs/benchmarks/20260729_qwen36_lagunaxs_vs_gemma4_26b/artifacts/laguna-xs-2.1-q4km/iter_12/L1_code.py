from collections import deque

class JobQueue:
    def __init__(self):
        self.pending = deque()
        self.results = {}

    def add_job(self, job_id: str, data: dict) -> str:
        if job_id in self.results:
            raise ValueError("Job ID already exists")
        self.pending.append(job_id)
        self.results[job_id] = None
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        return self.results.get(job_id)