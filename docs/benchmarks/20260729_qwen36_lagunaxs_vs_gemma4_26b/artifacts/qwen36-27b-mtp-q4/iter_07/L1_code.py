from collections import deque

class JobQueue:
    def __init__(self):
        self._pending = deque()
        self._results = {}

    def add_job(self, job_id: str, data: dict) -> str:
        self._pending.append({"job_id": job_id, "data": data})
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        return self._results.get(job_id)

    def process(self):
        while self._pending:
            job = self._pending.popleft()
            self._results[job["job_id"]] = {
                "job_id": job["job_id"],
                "status": "completed",
                "data": job["data"]
            }