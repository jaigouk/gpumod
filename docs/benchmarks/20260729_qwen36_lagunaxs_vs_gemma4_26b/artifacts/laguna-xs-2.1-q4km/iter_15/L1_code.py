from collections import deque

class JobQueue:
    def __init__(self):
        self.queue = deque()
        self.results_dict = {}

    def add_job(self, job_id: str, data: dict) -> str:
        self.queue.append(job_id)
        self.results_dict[job_id] = data
        return job_id

    def get_result(self, job_id: str):
        return self.results_dict.get(job_id) if job_id in self.results_dict else None