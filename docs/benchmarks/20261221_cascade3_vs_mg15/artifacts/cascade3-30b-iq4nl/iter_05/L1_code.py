from collections import deque

class JobQueue:
    def __init__(self):
        self._pending_jobs = deque()
        self._results = {}

    def add_job(self, job_id: str, data: dict) -> str:
        self._pending_jobs.append((job_id, data))
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        return self._results.get(job_id)

    def process_next_job(self) -> dict | None:
        if not self._pending_jobs:
            return None

        job_id, data = self._pending_jobs.popleft()
        result = {
            "job_id": job_id,
            "data": data,
            "status": "completed"
        }
        self._results[job_id] = result
        return result