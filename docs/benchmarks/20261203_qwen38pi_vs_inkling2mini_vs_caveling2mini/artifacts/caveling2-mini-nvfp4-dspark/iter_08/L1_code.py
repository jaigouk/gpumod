from collections import deque

class JobQueue:
    def __init__(self):
        self._pending = deque()
        self._jobs = {}
        self._results = {}

    def add_job(self, job_id: str, data: dict) -> str:
        if job_id in self._jobs:
            raise ValueError(f"duplicate job_id: {job_id}")
        self._jobs[job_id] = {"data": dict(data), "status": "pending"}
        self._pending.append(job_id)
        self._process_next()
        return job_id

    def _process_next(self):
        if not self._pending:
            return None
        job_id = self._pending.popleft()
        job = self._jobs[job_id]
        job["status"] = "completed"
        result = {"job_id": job_id, "status": "completed", "data": job["data"]}
        self._results[job_id] = result
        return result

    def process_next(self):
        return self._process_next()

    def process_all(self):
        while self._pending:
            self._process_next()

    def get_result(self, job_id: str):
        return self._results.get(job_id)