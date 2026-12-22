from collections import deque


class JobQueue:
    def __init__(self):
        self.queue = deque()
        self._queue = self.queue
        self.jobs = {}
        self.results = {}
        self._results = self.results

    def add_job(self, job_id: str, data: dict) -> str:
        self.queue.append((job_id, data))
        self.jobs[job_id] = data
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        return self.results.get(job_id)

    def process_next(self) -> dict | None:
        if not self.queue:
            return None
        job_id, data = self.queue.popleft()
        result = {"job_id": job_id, "data": data, "status": "completed"}
        self.results[job_id] = result
        self.jobs.pop(job_id, None)
        return result

    def process_all(self) -> list:
        processed = []
        while self.queue:
            processed.append(self.process_next())
        return processed