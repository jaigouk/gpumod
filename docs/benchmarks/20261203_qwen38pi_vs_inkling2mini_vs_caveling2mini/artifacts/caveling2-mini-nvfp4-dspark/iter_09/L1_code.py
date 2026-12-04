from collections import deque


class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._results = {}
        self._queued_ids = set()

    def add_job(self, job_id: str, data: dict) -> str:
        if job_id in self._results or job_id in self._queued_ids:
            raise ValueError(f"Duplicate job_id: {job_id}")
        self._queue.append({"job_id": job_id, "data": data})
        self._queued_ids.add(job_id)
        self._process()
        return job_id

    def _process(self):
        while self._queue:
            job = self._queue.popleft()
            self._queued_ids.discard(job["job_id"])
            self._results[job["job_id"]] = {
                "job_id": job["job_id"],
                "status": "completed",
                "data": job["data"],
            }

    def get_result(self, job_id: str) -> dict | None:
        return self._results.get(job_id)