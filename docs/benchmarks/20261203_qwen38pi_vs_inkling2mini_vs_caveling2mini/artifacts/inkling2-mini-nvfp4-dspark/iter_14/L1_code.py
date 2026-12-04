from collections import deque


class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._jobs = {}

    def add_job(self, job_id: str, data: dict) -> str:
        if not isinstance(job_id, str) or not job_id:
            raise ValueError("job_id must be a non-empty string")
        if job_id in self._jobs:
            raise ValueError(f"job_id {job_id!r} already exists")

        self._jobs[job_id] = {
            "data": dict(data),
            "status": "pending",
            "result": None,
        }
        self._queue.append(job_id)
        return job_id

    def process_next(self) -> str | None:
        if not self._queue:
            return None

        job_id = self._queue.popleft()
        job = self._jobs[job_id]
        job["status"] = "processed"
        job["result"] = {
            "job_id": job_id,
            "status": "completed",
            "data": dict(job["data"]),
        }
        return job_id

    def process_all(self) -> list[str]:
        completed = []
        while self._queue:
            job_id = self.process_next()
            if job_id is not None:
                completed.append(job_id)
        return completed

    def get_result(self, job_id: str) -> dict | None:
        job = self._jobs.get(job_id)
        if job is None or job["status"] != "processed":
            return None
        return dict(job["result"])