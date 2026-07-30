import collections

class JobQueue:
    def __init__(self):
        self._queue = collections.deque()
        self._results = {}

    def add_job(self, job_id: str, data: dict) -> str:
        self._queue.append({"job_id": job_id, "data": data})
        return job_id

    def _process_job(self, job: dict) -> dict:
        return {"status": "completed", "data": job["data"]}

    def get_result(self, job_id: str) -> dict | None:
        while self._queue:
            job = self._queue.popleft()
            self._results[job["job_id"]] = self._process_job(job)
            if job["job_id"] == job_id:
                return self._results[job_id]
        return self._results.get(job_id)