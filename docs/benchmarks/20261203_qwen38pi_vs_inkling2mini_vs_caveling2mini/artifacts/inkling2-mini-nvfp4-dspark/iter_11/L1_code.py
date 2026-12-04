from collections import deque


class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._jobs = {}
        self._results = {}

    def add_job(self, job_id: str, data: dict) -> str:
        if job_id in self._jobs or job_id in self._results:
            raise ValueError(f"Job ID '{job_id}' already exists")
        self._jobs[job_id] = data
        self._queue.append(job_id)
        return job_id

    def process_next(self):
        if not self._queue:
            return None
        job_id = self._queue.popleft()
        data = self._jobs.pop(job_id)
        self._results[job_id] = {
            "job_id": job_id,
            "status": "completed",
            "data": data,
        }
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        return self._results.get(job_id)