from collections import deque


class JobQueue:
    def __init__(self):
        self._pending = deque()
        self._jobs = {}
        self._results = {}

    def add_job(self, job_id: str, data: dict) -> str:
        if job_id in self._jobs or job_id in self._results:
            raise ValueError(f"Job with id '{job_id}' already exists")
        self._jobs[job_id] = {
            "job_id": job_id,
            "data": dict(data),
            "status": "pending",
        }
        self._pending.append(job_id)
        return job_id

    def process_next(self):
        if not self._pending:
            return None
        job_id = self._pending.popleft()
        job = self._jobs[job_id]
        job["status"] = "processing"
        result = {
            "job_id": job_id,
            "data": job["data"],
            "status": "completed",
        }
        job["status"] = "completed"
        self._results[job_id] = result
        return result

    def process_all(self):
        results = []
        while self._pending:
            results.append(self.process_next())
        return results

    def get_result(self, job_id: str):
        return self._results.get(job_id)

    def pending_count(self):
        return len(self._pending)