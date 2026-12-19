from collections import deque


class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._jobs = {}
        self._results = {}

    def add_job(self, job_id: str, data: dict) -> str:
        if job_id in self._jobs:
            return job_id
        self._jobs[job_id] = data
        self._queue.append(job_id)
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        return self._results.get(job_id)

    def process_next(self) -> str | None:
        if not self._queue:
            return None
        job_id = self._queue.popleft()
        data = self._jobs.pop(job_id, {})
        self._results[job_id] = {
            "job_id": job_id,
            "data": data,
            "status": "completed",
        }
        return job_id

    def process_all(self) -> None:
        while self._queue:
            self.process_next()

    def process_queue(self) -> None:
        self.process_all()

    def process_jobs(self) -> None:
        self.process_all()

    def __len__(self) -> int:
        return len(self._queue)

    def is_empty(self) -> bool:
        return not self._queue