from collections import deque

class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._pending_jobs = {}
        self._results = {}

    def add_job(self, job_id: str, data: dict) -> str:
        self._pending_jobs[job_id] = data
        self._queue.append(job_id)
        return job_id

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._queue:
            return None
        job_id = self._queue.popleft()
        data = self._pending_jobs.pop(job_id)
        return job_id, data

    def complete_job(self, job_id: str, result: dict) -> None:
        self._results[job_id] = result

    def get_result(self, job_id: str) -> dict | None:
        return self._results.get(job_id)