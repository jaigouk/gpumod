from collections import deque

class JobQueue:
    def __init__(self):
        self._jobs: deque[dict] = deque()
        self._results: dict[str, dict] = {}

    def add_job(self, job_id: str, data: dict) -> str:
        self._jobs.append({"job_id": job_id, "data": data})
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        return self._results.get(job_id)