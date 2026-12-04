from collections import deque


class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._jobs = {}
        self._results = {}

    def add_job(self, job_id: str, data: dict) -> str:
        if job_id in self._jobs:
            raise ValueError(f"Job ID '{job_id}' already exists")
        self._queue.append(job_id)
        self._jobs[job_id] = {"data": data, "status": "pending"}
        return job_id

    def process_next(self):
        if not self._queue:
            return None
        job_id = self._queue.popleft()
        job = self._jobs[job_id]
        job["status"] = "completed"
        result = {"job_id": job_id, "status": "completed", "data": job["data"]}
        self._results[job_id] = result
        return result

    def get_result(self, job_id: str):
        return self._results.get(job_id)