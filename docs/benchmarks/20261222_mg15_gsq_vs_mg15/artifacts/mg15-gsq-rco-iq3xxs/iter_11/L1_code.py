from collections import deque


class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._jobs = {}
        self._results = {}

    def add_job(self, job_id: str, data: dict) -> str:
        if job_id not in self._jobs:
            self._jobs[job_id] = {"job_id": job_id, "data": data, "status": "pending"}
            self._queue.append(job_id)
        return job_id

    def process_next(self) -> dict | None:
        if not self._queue:
            return None
        job_id = self._queue.popleft()
        job = self._jobs[job_id]
        job["status"] = "completed"
        result = {"job_id": job_id, "data": job["data"], "status": "completed"}
        self._results[job_id] = result
        return result

    def process_jobs(self) -> list[dict]:
        results = []
        while self._queue:
            result = self.process_next()
            if result is not None:
                results.append(result)
        return results

    def get_result(self, job_id: str) -> dict | None:
        return self._results.get(job_id)