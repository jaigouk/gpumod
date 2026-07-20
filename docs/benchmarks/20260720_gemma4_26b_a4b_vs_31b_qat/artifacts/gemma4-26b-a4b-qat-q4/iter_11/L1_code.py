from collections import deque
from typing import Dict, Optional, Callable, Any

class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._results: Dict[str, dict] = {}
        self._pending: Dict[str, dict] = {}

    def add_job(self, job_id: str, data: dict) -> str:
        """Adds a job to the queue and returns the job_id."""
        self._pending[job_id] = data
        self._queue.append(job_id)
        return job_id

    def process_next(self, worker_func: Callable[[dict], dict]) -> None:
        """
        Processes the next job in the queue using the provided worker function.
        Jobs are processed in FIFO order.
        """
        if not self._queue:
            return

        job_id = self._queue.popleft()
        data = self._pending.pop(job_id)

        # Execute the task and store the result
        result = worker_func(data)
        self._results[job_id] = result

    def get_result(self, job_id: str) -> dict | None:
        """Returns the result of a completed job, or None if not completed."""
        return self._results.get(job_id)