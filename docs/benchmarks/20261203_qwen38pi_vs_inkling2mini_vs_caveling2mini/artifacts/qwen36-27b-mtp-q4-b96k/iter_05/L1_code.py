from collections import deque

class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._results = {}

    def add_job(self, job_id: str, data: dict) -> str:
        self._queue.append({"job_id": job_id, "data": data})
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        while self._queue:
            job = self._queue.popleft()
            self._results[job["job_id"]] = job["data"]
            if job["job_id"] == job_id:
                break
        return self._results.get(job_id)