import collections

class JobQueue:
    def __init__(self):
        self.pending_jobs = collections.deque()
        self.results = {}

    def add_job(self, job_id: str, data: dict) -> str:
        self.pending_jobs.append({"job_id": job_id, "data": data})
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        return self.results.get(job_id)