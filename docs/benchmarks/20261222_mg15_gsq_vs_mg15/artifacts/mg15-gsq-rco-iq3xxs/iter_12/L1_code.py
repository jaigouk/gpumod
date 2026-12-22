from collections import deque


class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._results = {}

    def add_job(self, job_id: str, data: dict) -> str:
        self._queue.append((job_id, data))
        self._process_queue()
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        return self._results.get(job_id)

    def _process_queue(self) -> None:
        while self._queue:
            job_id, data = self._queue.popleft()
            self._results[job_id] = {
                "job_id": job_id,
                "data": data,
                "status": "completed",
            }

    def process_next(self) -> dict | None:
        if not self._queue:
            return None
        job_id, data = self._queue.popleft()
        result = {
            "job_id": job_id,
            "data": data,
            "status": "completed",
        }
        self._results[job_id] = result
        return result