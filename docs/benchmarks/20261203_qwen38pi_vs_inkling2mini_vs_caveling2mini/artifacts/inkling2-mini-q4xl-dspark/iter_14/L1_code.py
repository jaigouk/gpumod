from collections import deque

class JobQueue:
    def __init__(self):
        self._jobs = deque()
        self._results = {}

    def add_job(self, job_id: str, data: dict) -> str:
        if job_id in self._results or any(jid == job_id for jid, _ in self._jobs):
            raise ValueError(f"Duplicate job_id: {job_id}")
        self._jobs.append((job_id, data))
        return job_id

    def process_next(self) -> bool:
        if not self._jobs:
            return False
        job_id, data = self._jobs.popleft()
        self._results[job_id] = {"job_id": job_id, "status": "completed", "data": data}
        return True

    def get_result(self, job_id: str) -> dict | None:
        return self._results.get(job_id)