from collections import deque


class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._results = {}

    def add_job(self, job_id: str, data: dict) -> str:
        if job_id in self._results or any(j[0] == job_id for j in self._queue):
            raise ValueError(f"Job with id '{job_id}' already exists")
        self._queue.append((job_id, data))
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        return self._results.get(job_id)

    def process_jobs(self):
        while self._queue:
            job_id, data = self._queue.popleft()
            # Simulate processing; in a real system, this would execute the task
            result = {"status": "completed", "job_id": job_id, "data": data}
            self._results[job_id] = result

    def process_next(self) -> dict | None:
        if not self._queue:
            return None
        job_id, data = self._queue.popleft()
        # Simulate processing
        result = {"status": "completed", "job_id": job_id, "data": data}
        self._results[job_id] = result
        return result