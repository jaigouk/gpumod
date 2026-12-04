from collections import deque

class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._pending = {}
        self._results = {}

    def add_job(self, job_id: str, data: dict) -> str:
        self._queue.append(job_id)
        self._pending[job_id] = data
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        return self._results.get(job_id)

    def process_jobs(self, process_func=None):
        while self._queue:
            job_id = self._queue.popleft()
            data = self._pending.pop(job_id)
            if process_func:
                self._results[job_id] = process_func(data)
            else:
                self._results[job_id] = {"status": "completed", "data": data}