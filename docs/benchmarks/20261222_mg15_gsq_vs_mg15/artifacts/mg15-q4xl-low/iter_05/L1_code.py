from collections import deque


class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._jobs = {}
        self._results = {}

    def add_job(self, job_id: str, data: dict) -> str:
        if job_id in self._jobs or job_id in self._results:
            raise ValueError(f"Duplicate job_id: {job_id}")
        job = {"job_id": job_id, "data": data}
        self._queue.append(job)
        self._jobs[job_id] = job
        self.process_all()
        return job_id

    def process_next(self):
        if not self._queue:
            return None
        job = self._queue.popleft()
        job_id = job["job_id"]
        result = {
            "job_id": job_id,
            "data": job["data"],
            "status": "completed",
        }
        self._results[job_id] = result
        del self._jobs[job_id]
        return result

    def process_all(self):
        while self._queue:
            self.process_next()

    def get_result(self, job_id: str) -> dict | None:
        return self._results.get(job_id)