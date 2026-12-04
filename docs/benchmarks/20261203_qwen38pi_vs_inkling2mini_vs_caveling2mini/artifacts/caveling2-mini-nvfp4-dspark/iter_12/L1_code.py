from collections import deque


class JobQueue:
    def __init__(self):
        self._jobs = deque()          # pending jobs, FIFO
        self._results = {}            # completed results

    def add_job(self, job_id: str, data: dict) -> str:
        if job_id in self._results or any(j["job_id"] == job_id for j in self._jobs):
            raise ValueError(f"Job id '{job_id}' already exists")
        self._jobs.append({"job_id": job_id, "data": data})
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        return self._results.get(job_id)

    def process_next(self) -> str | None:
        """Process the oldest pending job (FIFO). Returns its job_id or None."""
        if not self._jobs:
            return None
        job = self._jobs.popleft()
        self._results[job["job_id"]] = {"status": "completed", "data": job["data"]}
        return job["job_id"]

    def process_all(self):
        while self.process_next() is not None:
            pass