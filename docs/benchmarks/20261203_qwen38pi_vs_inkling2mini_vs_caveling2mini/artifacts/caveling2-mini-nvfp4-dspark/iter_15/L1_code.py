from collections import deque


class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._jobs = {}

    def add_job(self, job_id: str, data: dict) -> str:
        if job_id in self._jobs:
            raise ValueError(f"job_id '{job_id}' already exists")
        self._jobs[job_id] = {
            "data": data,
            "status": "pending",
            "result": None,
        }
        self._queue.append(job_id)
        return job_id

    def process_next(self):
        if not self._queue:
            return None
        job_id = self._queue.popleft()
        job = self._jobs[job_id]
        job["status"] = "completed"
        job["result"] = {
            "job_id": job_id,
            "status": "completed",
            "data": job["data"],
        }
        return job_id

    def get_result(self, job_id: str):
        job = self._jobs.get(job_id)
        if job is None or job["status"] != "completed":
            return None
        return job["result"]