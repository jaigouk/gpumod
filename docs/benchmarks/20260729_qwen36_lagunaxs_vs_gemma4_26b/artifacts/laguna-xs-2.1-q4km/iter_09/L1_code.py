from collections import deque

class JobQueue:
    def __init__(self):
        self.q = deque()
        self.job_data = {}
        self.results = {}

    def add_job(self, job_id: str, data: dict) -> str:
        self.q.append(job_id)
        self.job_data[job_id] = data
        self.results[job_id] = None
        return job_id

    def get_result(self, job_id: str):
        return self.results.get(job_id)