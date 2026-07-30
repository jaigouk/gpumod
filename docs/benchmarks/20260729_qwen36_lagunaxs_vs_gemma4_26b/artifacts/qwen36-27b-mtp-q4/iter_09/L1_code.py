from collections import deque

class JobQueue:
    def __init__(self):
        self._pending = deque()
        self._results = {}

    def add_job(self, job_id: str, data: dict) -> str:
        self._pending.append((job_id, data))
        return job_id

    def process_jobs(self):
        while self._pending:
            job_id, data = self._pending.popleft()
            self._results[job_id] = data

    def get_result(self, job_id: str) -> dict | None:
        return self._results.get(job_id)