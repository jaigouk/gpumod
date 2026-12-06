from collections import deque


class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._results = {}

    def add_job(self, job_id: str, data: dict) -> str:
        self._queue.append((job_id, data))
        return job_id

    def process_next(self, handler=None):
        """Process the next job in FIFO order. Optional handler processes the data."""
        if not self._queue:
            return None
        job_id, data = self._queue.popleft()
        result = handler(data) if handler else {"job_id": job_id, "status": "completed"}
        self._results[job_id] = result
        return job_id

    def process_all(self, handler=None):
        while self._queue:
            self.process_next(handler)

    def get_result(self, job_id: str) -> dict | None:
        return self._results.get(job_id)