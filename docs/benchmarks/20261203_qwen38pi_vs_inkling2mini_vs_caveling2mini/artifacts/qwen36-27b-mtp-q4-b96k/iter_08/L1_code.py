from collections import deque

class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._jobs = {}

    def add_job(self, job_id: str, data: dict) -> str:
        self._queue.append(job_id)
        self._jobs[job_id] = {"data": data, "status": "pending", "result": None}
        return job_id

    def process_next(self) -> dict | None:
        if not self._queue:
            return None
        job_id = self._queue.popleft()
        job = self._jobs[job_id]
        job["result"] = {**job["data"], "status": "completed"}
        job["status"] = "completed"
        return job["result"]

    def get_result(self, job_id: str) -> dict | None:
        job = self._jobs.get(job_id)
        return job.get("result") if job and job["status"] == "completed" else None