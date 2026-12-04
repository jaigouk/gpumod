from collections import deque


class JobQueue:
    def __init__(self):
        self._jobs = deque()
        self._results = {}
        self._seen = set()

    def add_job(self, job_id: str, data: dict) -> str:
        if not isinstance(job_id, str) or not job_id:
            raise ValueError("job_id must be a non-empty string")
        if job_id in self._seen:
            raise ValueError(f"duplicate job_id: {job_id}")

        self._seen.add(job_id)
        self._jobs.append({"id": job_id, "data": dict(data)})

        while self._jobs:
            job = self._jobs.popleft()
            self._results[job["id"]] = {
                "job_id": job["id"],
                "data": job["data"],
                "status": "completed",
            }

        return job_id

    def get_result(self, job_id: str) -> dict | None:
        return self._results.get(job_id)