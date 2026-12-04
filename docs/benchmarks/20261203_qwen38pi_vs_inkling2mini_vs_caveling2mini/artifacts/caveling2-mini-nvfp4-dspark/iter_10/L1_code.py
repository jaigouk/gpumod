from collections import deque


class JobQueue:
    def __init__(self):
        self._jobs = {}
        self._pending = deque()

    def add_job(self, job_id: str, data: dict) -> str:
        original = job_id
        counter = 1
        while job_id in self._jobs:
            job_id = f"{original}_{counter}"
            counter += 1
        self._jobs[job_id] = {
            "job_id": job_id,
            "data": data,
            "status": "pending",
            "result": None,
        }
        self._pending.append(job_id)
        return job_id

    def process_next(self) -> str | None:
        if not self._pending:
            return None
        job_id = self._pending.popleft()
        job = self._jobs[job_id]
        job["status"] = "completed"
        job["result"] = {
            "job_id": job_id,
            "status": "completed",
            "data": job["data"],
        }
        return job_id

    def process_all(self) -> None:
        while self._pending:
            self.process_next()

    def get_result(self, job_id: str) -> dict | None:
        job = self._jobs.get(job_id)
        if job is None or job["status"] != "completed":
            return None
        return job["result"]