import threading
from collections import deque
from typing import Optional


class JobQueue:
    def __init__(self):
        self._queue: deque[tuple[str, dict]] = deque()
        self._results: dict[str, dict] = {}
        self._lock = threading.Lock()
        self._processed: set[str] = set()

    def add_job(self, job_id: str, data: dict) -> str:
        with self._lock:
            if job_id in self._results or job_id in self._processed:
                raise ValueError(f"Job ID '{job_id}' already exists")
            self._queue.append((job_id, data))
        return job_id

    def _process_next(self) -> Optional[tuple[str, dict]]:
        with self._lock:
            if not self._queue:
                return None
            job_id, data = self._queue.popleft()
            self._processed.add(job_id)
            # Simulate processing: store the data as result
            self._results[job_id] = {"status": "completed", "data": data}
            return job_id, data

    def get_result(self, job_id: str) -> Optional[dict]:
        with self._lock:
            if job_id in self._results:
                return self._results[job_id]
            # If the job is still in the queue or not yet processed, process all pending jobs first?
            # The requirement says "After processing..." implying that by the time get_result is called,
            # the job should be processed. But we need a way to trigger processing.
            # Let's process all available jobs until this one is done or queue is empty.
            while self._queue:
                next_job_id, _ = self._process_next()
                if next_job_id == job_id:
                    break
            return self._results.get(job_id)