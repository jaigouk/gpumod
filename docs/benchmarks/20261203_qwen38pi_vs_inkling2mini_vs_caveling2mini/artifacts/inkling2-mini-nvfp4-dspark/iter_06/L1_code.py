from collections import deque

class JobQueue:
    def __init__(self):
        self._pending = deque()
        self._jobs = {}
        self._results = {}

    def add_job(self, job_id: str, data: dict) -> str:
        if job_id in self._jobs:
            raise ValueError(f"Job '{job_id}' already exists")

        self._jobs[job_id] = {
            "job_id": job_id,
            "data": dict(data),
            "status": "pending",
        }
        self._pending.append(job_id)

        while self._pending:
            current_id = self._pending.popleft()
            current = self._jobs[current_id]
            current["status"] = "completed"
            self._results[current_id] = current["data"]

        return job_id

    def get_result(self, job_id: str) -> dict | None:
        job = self._jobs.get(job_id)
        if job is None or job["status"] != "completed":
            return None
        return self._results.get(job_id)