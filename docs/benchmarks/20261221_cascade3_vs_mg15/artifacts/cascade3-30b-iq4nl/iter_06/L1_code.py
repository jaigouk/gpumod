from collections import deque

class JobQueue:
    def __init__(self):
        self._pending_jobs = deque()
        self._results = {}

    def add_job(self, job_id: str, data: dict) -> str:
        self._pending_jobs.append((job_id, data))
        return job_id

    def process_next_job(self) -> str | None:
        if not self._pending_jobs:
            return None
        job_id, data = self._pending_jobs.popleft()
        self._results[job_id] = {"status": "completed", "data": data}
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        return self._results.get(job_id)