from collections import deque

class JobQueue:
    def __init__(self):
        self.queue = deque()
        self.jobs = {}

    def add_job(self, job_id: str, data: dict) -> str:
        self.queue.append(job_id)
        self.jobs[job_id] = {"data": data, "result": None}
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        if job_id in self.jobs:
            return self.jobs[job_id]["result"]
        return None