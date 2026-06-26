from collections import deque

class JobQueue:
    def __init__(self):
        self._queue: deque = deque()
        self._results: dict[str, dict | None] = {}

    def add_job(self, job_id: str, data: dict) -> str:
        self._queue.append({"job_id": job_id, "data": data})
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        return self._results.get(job_id)

    def process_job(self) -> str | None:
        if not self._queue:
            return None
        job = self._queue.popleft()
        job_id = job["job_id"]
        self._results[job_id] = {"status": "completed", "data": job["data"]}
        return job_id