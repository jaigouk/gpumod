from collections import deque


class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._results = {}

    def add_job(self, job_id: str, data: dict) -> str:
        self._queue.append((job_id, data))
        return job_id

    def _process_next(self):
        if not self._queue:
            return None
        job_id, data = self._queue.popleft()
        result = {"job_id": job_id, "data": data, "status": "completed"}
        self._results[job_id] = result
        return result

    def process_all(self):
        while self._queue:
            self._process_next()

    def get_result(self, job_id: str) -> dict | None:
        if job_id in self._results:
            return self._results[job_id]
        while self._queue:
            result = self._process_next()
            if result["job_id"] == job_id:
                return result
            if result["job_id"] != job_id and job_id not in [
                queued_id for queued_id, _ in self._queue
            ]:
                break
        return self._results.get(job_id)