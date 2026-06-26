from collections import deque
import uuid


class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._results = {}
        self._processed = set()

    def add_job(self, job_id: str, data: dict) -> str:
        self._queue.append({"job_id": job_id, "data": data})
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        if job_id in self._results:
            return self._results[job_id]
        return None

    def process_job(self, job_id: str, result: dict):
        if job_id in self._queue:
            self._queue.remove({"job_id": job_id, "data": None})
        self._results[job_id] = result
        self._processed.add(job_id)

    @property
    def pending_jobs(self) -> list[dict]:
        return [{"job_id": job["job_id"], "data": job["data"]} for job in self._queue]

    @property
    def completed_jobs(self) -> list[str]:
        return list(self._processed)