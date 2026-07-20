from collections import deque
from typing import Dict, Optional, Any, Callable

class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._results: Dict[str, Any] = {}

    def add_job(self, job_id: str, data: dict) -> str:
        self._queue.append((job_id, data))
        return job_id

    def get_result(self, job_id: str) -> Optional[dict]:
        return self._results.get(job_id)

    def process_next(self, processor: Callable[[dict], dict]) -> Optional[str]:
        if not self._queue:
            return None

        job_id, data = self._queue.popleft()
        result = processor(data)
        self._results[job_id] = result
        return job_id