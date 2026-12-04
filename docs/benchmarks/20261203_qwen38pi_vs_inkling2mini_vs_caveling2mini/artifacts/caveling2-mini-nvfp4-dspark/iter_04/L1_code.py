from collections import deque


class JobQueue:
    def __init__(self):
        self._jobs = deque()
        self._seen = set()
        self._results = {}

    def add_job(self, job_id: str, data: dict) -> str:
        if not isinstance(job_id, str) or not job_id:
            raise ValueError("job_id must be a non-empty string")
        if not isinstance(data, dict):
            raise TypeError("data must be a dict")
        if job_id in self._seen:
            raise ValueError("duplicate job_id")
        self._seen.add(job_id)
        self._jobs.append((job_id, dict(data)))
        return job_id

    def process_next(self):
        if not self._jobs:
            return None
        job_id, data = self._jobs.popleft()
        self._results[job_id] = {
            "job_id": job_id,
            "status": "completed",
            "data": dict(data),
        }
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        result = self._results.get(job_id)
        if result is None:
            return None
        return dict(result)