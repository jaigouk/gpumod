from collections import deque


class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._results = {}

    def add_job(self, job_id: str, data: dict) -> str:
        if job_id in self._results or any(job[0] == job_id for job in self._queue):
            raise ValueError(f"Job with id '{job_id}' already exists")
        self._queue.append((job_id, data))
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        return self._results.get(job_id)

    def process_next(self, handler=None):
        if not self._queue:
            return None
        job_id, data = self._queue.popleft()
        if handler is not None:
            result = handler(data)
        else:
            result = {"status": "completed", "job_id": job_id, "data": data}
        self._results[job_id] = result
        return job_id

    def process_all(self, handler=None):
        while self._queue:
            self.process_next(handler)

    def pending_count(self) -> int:
        return len(self._queue)

    def __len__(self):
        return len(self._queue) + len(self._results)