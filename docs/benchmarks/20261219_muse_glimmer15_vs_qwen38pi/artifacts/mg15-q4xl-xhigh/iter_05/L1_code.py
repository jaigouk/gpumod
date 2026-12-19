from collections import deque


class JobQueue:
    def __init__(self):
        self.queue = deque()
        self.results = {}

    def add_job(self, job_id: str, data: dict) -> str:
        self.queue.append((job_id, data))
        self._process_queue()
        return job_id

    def _process_queue(self) -> None:
        while self.queue:
            job_id, data = self.queue.popleft()
            self.results[job_id] = dict(data)

    def get_result(self, job_id: str) -> dict | None:
        return self.results.get(job_id)