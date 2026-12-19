from collections import deque


class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._jobs = {}
        self._results = {}

    def add_job(self, job_id: str, data: dict) -> str:
        if job_id in self._jobs:
            raise ValueError(f"Job ID '{job_id}' already exists")
        job = {"job_id": job_id, "data": data, "status": "pending"}
        self._jobs[job_id] = job
        self._queue.append(job)
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        return self._results.get(job_id)

    def process_next(self) -> dict | None:
        if not self._queue:
            return None
        job = self._queue.popleft()
        job["status"] = "completed"
        result = {"job_id": job["job_id"], "data": job["data"], "status": "completed"}
        self._results[job["job_id"]] = result
        return result

    def process_all(self) -> list:
        results = []
        while self._queue:
            results.append(self.process_next())
        return results