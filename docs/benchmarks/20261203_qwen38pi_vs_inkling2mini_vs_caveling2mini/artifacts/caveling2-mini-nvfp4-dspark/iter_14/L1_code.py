from collections import deque


class JobQueue:
    def __init__(self):
        self._pending = deque()
        self._jobs = {}       # job_id -> {"data": dict, "status": str}
        self._results = {}    # job_id -> result dict

    def add_job(self, job_id: str, data: dict) -> str:
        if job_id in self._jobs or job_id in self._results:
            raise ValueError(f"Duplicate job_id: {job_id}")
        self._jobs[job_id] = {"data": data, "status": "pending"}
        self._pending.append(job_id)
        return job_id

    def process_next(self):
        if not self._pending:
            return None
        job_id = self._pending.popleft()
        job = self._jobs[job_id]
        job["status"] = "completed"
        self._results[job_id] = {
            "job_id": job_id,
            "status": "completed",
            "data": job["data"],
        }
        return job_id

    def process_all(self):
        while self._pending:
            self.process_next()

    def get_result(self, job_id: str):
        return self._results.get(job_id)