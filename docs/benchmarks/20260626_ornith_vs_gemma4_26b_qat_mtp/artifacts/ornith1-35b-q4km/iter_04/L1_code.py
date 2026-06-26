from collections import deque

class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._jobs = {}
        self._results = {}

    def add_job(self, job_id: str, data: dict) -> str:
        self._queue.append(job_id)
        self._jobs[job_id] = data
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        return self._results.get(job_id)

    def process_job(self, job_id: str) -> None:
        if job_id in self._jobs:
            self._results[job_id] = {"status": "completed", "output": self._jobs.pop(job_id)}
            self._queue = deque(j for j in self._queue if j != job_id)

    def process_next(self) -> str | None:
        if self._queue:
            job_id = self._queue.popleft()
            self._results[job_id] = {"status": "completed", "output": self._jobs.pop(job_id)}
            return job_id
        return None