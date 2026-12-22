from collections import deque


class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._results = {}

    def add_job(self, job_id: str, data: dict) -> str:
        self._queue.append((job_id, data))
        self._process_jobs()
        return job_id

    def _process_jobs(self):
        while self._queue:
            job_id, data = self._queue.popleft()
            self._results[job_id] = dict(data)

    def get_result(self, job_id: str) -> dict | None:
        return self._results.get(job_id)