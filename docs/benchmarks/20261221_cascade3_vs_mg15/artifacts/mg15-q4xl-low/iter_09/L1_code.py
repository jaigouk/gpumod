from collections import deque


class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._jobs = {}
        self._results = {}

    def add_job(self, job_id: str, data: dict) -> str:
        job = {"job_id": job_id, "data": data}
        self._jobs[job_id] = job
        self._queue.append(job)
        self._process_queue()
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        return self._results.get(job_id)

    def _process_queue(self):
        while self._queue:
            job = self._queue.popleft()
            self._results[job["job_id"]] = {
                "job_id": job["job_id"],
                "data": job["data"],
                "status": "completed",
            }