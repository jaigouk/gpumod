from collections import deque


class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._pending = {}
        self._results = {}

    def add_job(self, job_id: str, data: dict) -> str:
        if job_id in self._pending or job_id in self._results:
            raise ValueError(f"Duplicate job_id: {job_id}")
        self._pending[job_id] = data
        self._queue.append(job_id)
        return job_id

    def process_next(self) -> str | None:
        if not self._queue:
            return None
        job_id = self._queue.popleft()
        data = self._pending.pop(job_id)
        self._results[job_id] = {
            "job_id": job_id,
            "status": "completed",
            "data": data,
        }
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        return self._results.get(job_id)