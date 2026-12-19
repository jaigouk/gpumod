from collections import deque


class JobQueue:
    def __init__(self, handler=None):
        """
        handler: optional callable(job_id, data) -> result dict.
                 If not provided, jobs are completed with a default result.
        """
        self._queue = deque()          # pending jobs, FIFO
        self._results = {}             # job_id -> result
        self._jobs = {}                # job_id -> {"data": ..., "status": ...}
        self._handler = handler

    def add_job(self, job_id: str, data: dict) -> str:
        if job_id in self._jobs:
            raise ValueError(f"Duplicate job_id: {job_id}")
        self._jobs[job_id] = {"data": data, "status": "pending"}
        self._queue.append(job_id)
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        job = self._jobs.get(job_id)
        if job is None:
            raise KeyError(f"Unknown job_id: {job_id}")
        if job["status"] != "completed":
            return None
        return self._results[job_id]

    def process_job(self, job_id: str | None = None) -> dict | None:
        """Process the oldest pending job (or a specific job)."""
        if job_id is None:
            if not self._queue:
                return None
            job_id = self._queue.popleft()
        elif job_id not in self._queue:
            raise KeyError(f"Job {job_id} is not pending")
        self._queue.remove(job_id)

        job = self._jobs[job_id]
        if self._handler is not None:
            result = self._handler(job_id, job["data"])
        else:
            result = {
                "job_id": job_id,
                "status": "completed",
                "echo": job["data"],
            }
        self._results[job_id] = result
        job["status"] = "completed"
        return result

    def process_all(self) -> int:
        count = 0
        while self._queue:
            self.process_job()
            count += 1
        return count

    def pending_count(self) -> int:
        return len(self._queue)

    def is_completed(self, job_id: str) -> bool:
        job = self._jobs.get(job_id)
        return job is not None and job["status"] == "completed"