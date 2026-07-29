from collections import deque
import uuid

class JobQueue:
    def __init__(self):
        self.queue = deque()
        self.results = {}

    def add_job(self, job_id: str, data: dict) -> str:
        job = {"job_id": job_id, "data": data}
        self.queue.append(job)
        return job_id

    def get_result(self, job_id: str):
        return self.results.get(job_id)