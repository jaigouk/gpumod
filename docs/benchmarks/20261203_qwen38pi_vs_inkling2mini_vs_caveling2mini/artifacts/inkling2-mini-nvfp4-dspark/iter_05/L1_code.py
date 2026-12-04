from collections import deque

class JobQueue:
    def __init__(self):
        self._pending = deque()
        self._results = {}

    def add_job(self, job_id: str, data: dict) -> str:
        if job_id in self._results:
            raise ValueError(f"Job with id '{job_id}' already exists")
        if any(job["job_id"] == job_id for job in self._pending):
            raise ValueError(f"Job with id '{job_id}' already exists")
        self._pending.append({"job_id": job_id, "data": data})
        return job_id

    def process_next(self):
        if not self._pending:
            return None
        job = self._pending.popleft()
        self._results[job["job_id"]] = {
            "job_id": job["job_id"],
            "status": "completed",
            "data": job["data"],
        }
        return job["job_id"]

    def process_all(self):
        while self._pending:
            self.process_next()

    def get_result(self, job_id: str):
        return self._results.get(job_id)