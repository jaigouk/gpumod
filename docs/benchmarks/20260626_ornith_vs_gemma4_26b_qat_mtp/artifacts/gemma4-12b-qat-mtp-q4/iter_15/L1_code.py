from collections import deque

class JobQueue:
    def __init__(self):
        self.queue = deque()
        self.jobs = {}
        self.results = {}

    def add_job(self, job_id: str, data: dict) -> str:
        self.queue.append(job_id)
        self.jobs[job_id] = data
        return job_id

    def process_next_job(self) -> None:
        if self.queue:
            job_id = self.queue.popleft()
            data = self.jobs.pop(job_id)
            # Simulate job processing
            self.results[job_id] = {"status": "completed", "data": data}

    def get_result(self, job_id: str) -> dict | None:
        return self.results.get(job_id)