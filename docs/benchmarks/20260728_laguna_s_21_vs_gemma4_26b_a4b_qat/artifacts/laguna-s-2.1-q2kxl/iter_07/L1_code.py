from collections import deque

class JobQueue:
    def __init__(self):
        self.jobs = deque()  # Each element is (job_id, data)
        self.results = {}    # Maps job_id to its result

    def add_job(self, job_id: str, data: dict) -> str:
        if job_id in self.results or any(existing_id == job_id for existing_id, _ in self.jobs):
            raise ValueError("Job ID already exists")
        self.jobs.append((job_id, data))
        return job_id

    def process_jobs(self):
        while self.jobs:
            job_id, data = self.jobs.popleft()
            # Simulate processing the job (result is just the input data here)
            # In a real scenario, you'd perform actual processing here
            self.results[job_id] = data  # Storing processed result

    def get_result(self, job_id: str) -> dict | None:
        return self.results.get(job_id, None)