from collections import deque

class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._results = {}
        self._job_ids = set()

    def add_job(self, job_id: str, data: dict) -> str:
        if job_id in self._job_ids:
            raise ValueError(f"Job {job_id} already exists.")
        self._queue.append((job_id, data))
        self._job_ids.add(job_id)
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        return self._results.get(job_id)