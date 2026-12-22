from collections import deque


class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._results = {}
        self._jobs = {}

    def add_job(self, job_id: str, data: dict) -> str:
        self._jobs[job_id] = data
        self._queue.append(job_id)
        self._process()
        return job_id

    def _process(self):
        while self._queue:
            job_id = self._queue.popleft()
            data = self._jobs.pop(job_id, {})
            self._results[job_id] = {"job_id": job_id, "data": data, "status": "completed"}

    def get_result(self, job_id: str) -> dict | None:
        return self._results.get(job_id)