from collections import deque


class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._results = {}

    def add_job(self, job_id: str, data: dict) -> str:
        self._queue.append((job_id, data))
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        return self._results.get(job_id)

    def process_next(self) -> None:
        """Process the next job in the queue (FIFO)."""
        if self._queue:
            job_id, data = self._queue.popleft()
            # Simulate processing by storing the result
            self._results[job_id] = {"status": "completed", "data": data}

    def process_all(self) -> None:
        """Process all pending jobs in the queue."""
        while self._queue:
            self.process_next()