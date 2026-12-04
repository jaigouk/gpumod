from collections import deque


class JobQueue:
    def __init__(self):
        self._queue = deque()  # FIFO order of pending job_ids
        self._jobs = {}        # job_id -> job record

    def add_job(self, job_id: str, data: dict) -> str:
        if job_id in self._jobs:
            raise ValueError(f"Duplicate job_id: {job_id!r}")
        self._jobs[job_id] = {
            "data": dict(data),
            "status": "pending",
            "result": None,
        }
        self._queue.append(job_id)
        self._process_pending()
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        job = self._jobs.get(job_id)
        if job is None or job["status"] != "completed":
            return None
        return dict(job["result"])

    def _process_pending(self):
        while self._queue:
            job_id = self._queue.popleft()
            job = self._jobs[job_id]
            result = self._execute(job["data"])
            job["status"] = "completed"
            job["result"] = result

    def _execute(self, data: dict) -> dict:
        # Simulated job processing; replace with real worker logic.
        return dict(data)