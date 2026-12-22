from collections import deque


class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._jobs = {}
        self._results = {}

    def add_job(self, job_id: str, data: dict) -> str:
        job = {"job_id": job_id, "data": data}
        self._queue.append(job)
        self._jobs[job_id] = job
        self.process_next()
        return job_id

    def process_next(self):
        if not self._queue:
            return None
        job = self._queue.popleft()
        self._results[job["job_id"]] = {
            "job_id": job["job_id"],
            "status": "completed",
            "data": job["data"],
        }
        return job

    def process_all(self):
        while self._queue:
            self.process_next()

    def get_result(self, job_id: str) -> dict | None:
        return self._results.get(job_id)