from collections import deque


class JobQueue:
    def __init__(self, handler=None):
        self._pending = deque()
        self._jobs = {}
        self._handler = handler

    def add_job(self, job_id: str, data: dict) -> str:
        if job_id in self._jobs:
            raise ValueError(f"duplicate job_id: {job_id}")
        self._jobs[job_id] = {"data": data, "status": "pending", "result": None}
        self._pending.append(job_id)
        return job_id

    def get_result(self, job_id: str):
        job = self._jobs.get(job_id)
        if job is None or job["status"] != "completed":
            return None
        return job["result"]

    def get_status(self, job_id: str):
        job = self._jobs.get(job_id)
        return job["status"] if job else None

    def process_next(self):
        if not self._pending:
            return None
        job_id = self._pending.popleft()
        job = self._jobs[job_id]
        job["status"] = "processing"
        try:
            job["result"] = self._handler(job["data"]) if self._handler else dict(job["data"])
            job["status"] = "completed"
        except Exception as exc:
            job["status"] = "failed"
            job["result"] = {"error": str(exc)}
        return job_id

    def process_all(self):
        processed = []
        while self._pending:
            processed.append(self.process_next())
        return processed

    def __len__(self):
        return len(self._pending)