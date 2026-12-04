from collections import deque


class JobQueue:
    def __init__(self):
        self._jobs = {}          # job_id -> job record
        self._pending = deque()  # job_ids in FIFO order

    def add_job(self, job_id: str, data: dict) -> str:
        if job_id in self._jobs:
            raise ValueError(f"Job ID '{job_id}' already exists")
        self._jobs[job_id] = {
            "job_id": job_id,
            "data": data,
            "status": "pending",
            "result": None,
        }
        self._pending.append(job_id)
        return job_id

    def process_next(self) -> str | None:
        """Process the next pending job in FIFO order. Returns job_id or None."""
        if not self._pending:
            return None
        job_id = self._pending.popleft()
        job = self._jobs[job_id]
        job["status"] = "completed"
        job["result"] = dict(job["data"])
        return job_id

    def process_all(self) -> None:
        """Process all pending jobs in FIFO order."""
        while self.process_next() is not None:
            pass

    def get_result(self, job_id: str) -> dict | None:
        job = self._jobs.get(job_id)
        if job is None or job["status"] != "completed":
            return None
        return job["result"]