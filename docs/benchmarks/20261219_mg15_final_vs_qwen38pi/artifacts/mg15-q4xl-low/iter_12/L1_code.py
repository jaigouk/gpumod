from collections import deque


class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._results = {}
        self._pending = set()

    def add_job(self, job_id: str, data: dict) -> str:
        self._queue.append((job_id, data))
        self._pending.add(job_id)
        self.process_jobs()
        return job_id

    def process_jobs(self):
        while self._queue:
            job_id, data = self._queue.popleft()
            self._pending.discard(job_id)
            self._results[job_id] = {
                "job_id": job_id,
                "data": data,
                "status": "completed",
            }

    def process_all(self):
        self.process_jobs()

    def get_result(self, job_id: str) -> dict | None:
        return self._results.get(job_id)