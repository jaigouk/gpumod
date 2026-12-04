from collections import deque


class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._jobs = {}
        self._results = {}

    def add_job(self, job_id: str, data: dict) -> str:
        if job_id in self._jobs:
            raise ValueError(f"Job ID '{job_id}' already exists")
        self._jobs[job_id] = {"id": job_id, "data": data, "status": "pending"}
        self._queue.append(job_id)
        while self._queue:
            current_id = self._queue.popleft()
            job = self._jobs[current_id]
            job["status"] = "completed"
            self._results[current_id] = {
                "job_id": current_id,
                "status": "completed",
                "data": job["data"],
            }
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        return self._results.get(job_id)