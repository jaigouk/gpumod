from collections import deque


class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._jobs = {}
        self._results = {}

    def add_job(self, job_id: str, data: dict) -> str:
        if job_id not in self._jobs:
            self._queue.append((job_id, data))
            self._jobs[job_id] = data
        self._process()
        return job_id

    def _process(self):
        while self._queue:
            job_id, data = self._queue.popleft()
            self._results[job_id] = {
                "job_id": job_id,
                "data": data,
                "status": "completed",
            }

    def get_result(self, job_id: str) -> dict | None:
        return self._results.get(job_id)