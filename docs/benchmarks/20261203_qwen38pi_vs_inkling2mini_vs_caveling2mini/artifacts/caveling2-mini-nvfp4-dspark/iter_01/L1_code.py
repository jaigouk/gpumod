from collections import deque


class JobQueue:
    def __init__(self):
        self._pending = deque()
        self._jobs = {}
        self._results = {}

    def add_job(self, job_id: str, data: dict) -> str:
        if job_id in self._jobs or job_id in self._results:
            raise ValueError(f"Duplicate job_id: {job_id}")
        self._pending.append(job_id)
        self._jobs[job_id] = data
        return job_id

    def process_next(self):
        if not self._pending:
            return None
        job_id = self._pending.popleft()
        data = self._jobs.pop(job_id)
        result = {"job_id": job_id, "status": "completed", "data": data}
        self._results[job_id] = result
        return result

    def get_result(self, job_id: str):
        return self._results.get(job_id)