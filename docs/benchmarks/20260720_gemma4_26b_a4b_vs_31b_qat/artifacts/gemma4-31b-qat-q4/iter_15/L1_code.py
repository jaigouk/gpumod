from collections import deque

class JobQueue:
    def __init__(self):
        self.pending_jobs = deque()
        self.results = {}

    def add_job(self, job_id: str, data: dict) -> str:
        self.pending_jobs.append((job_id, data))
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        return self.results.get(job_id)

    def process_next(self) -> str | None:
        if not self.pending_jobs:
            return None

        job_id, data = self.pending_jobs.popleft()

        # Simulate processing the job
        result = {"status": "completed", "output": f"Processed {data}"}
        self.results[job_id] = result

        return job_id