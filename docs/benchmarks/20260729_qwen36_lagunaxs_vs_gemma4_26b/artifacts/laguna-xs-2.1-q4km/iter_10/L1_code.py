from collections import deque

class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._results = {}

    def add_job(self, job_id: str, data: dict) -> str:
        if job_id in self._results or any(job[0] == job_id for job in self._queue):
            raise ValueError(f"Job id '{job_id}' already exists")
        self._queue.append((job_id, data))
        self._results[job_id] = None
        return job_id

    def get_result(self, job_id: str):
        return self._results.get(job_id)