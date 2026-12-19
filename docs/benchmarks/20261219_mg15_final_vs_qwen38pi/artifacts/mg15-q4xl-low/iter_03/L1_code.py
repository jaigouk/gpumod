from collections import deque


class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._results = {}

    def add_job(self, job_id: str, data: dict) -> str:
        job = {"job_id": job_id, "data": data}
        self._queue.append(job)
        self._process(job)
        return job_id

    def _process(self, job: dict) -> None:
        self._queue.remove(job)
        self._results[job["job_id"]] = {
            "job_id": job["job_id"],
            "status": "completed",
            "data": job["data"],
        }

    def process_next(self) -> dict | None:
        if not self._queue:
            return None
        job = self._queue[0]
        self._process(job)
        return self._results[job["job_id"]]

    def process_all(self) -> None:
        while self._queue:
            self.process_next()

    def get_result(self, job_id: str) -> dict | None:
        return self._results.get(job_id)