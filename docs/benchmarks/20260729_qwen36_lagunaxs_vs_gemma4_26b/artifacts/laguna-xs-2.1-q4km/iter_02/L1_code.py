from collections import deque

class JobQueue:
    def __init__(self):
        self.queue = deque()
        self.job_results = {}

    def add_job(self, job_id: str, data: dict) -> str:
        self.queue.append(job_id)
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        return self.job_results.get(job_id)