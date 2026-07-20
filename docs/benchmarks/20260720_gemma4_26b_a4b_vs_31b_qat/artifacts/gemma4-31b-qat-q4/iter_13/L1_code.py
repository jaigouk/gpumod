from collections import deque
from typing import Dict, Optional

class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._results = {}

    def add_job(self, job_id: str, data: dict) -> str:
        self._queue.append((job_id, data))
        return job_id

    def get_result(self, job_id: str) -> Optional[dict]:
        return self._results.get(job_id)

    def process_next(self) -> Optional[str]:
        """Processes the next job in the FIFO queue."""
        if not self._queue:
            return None

        job_id, data = self._queue.popleft()
        # Simulate processing logic
        result = {"status": "completed", "processed_data": data}
        self._results[job_id] = result
        return job_id

    def process_all(self):
        """Processes all jobs currently in the queue."""
        while self._queue:
            self.process_next()