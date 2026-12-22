from collections import deque


class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._results = {}
        self._seen_ids = set()

    def add_job(self, job_id: str, data: dict) -> str:
        if job_id in self._seen_ids:
            raise ValueError(f"Duplicate job_id: {job_id}")
        self._seen_ids.add(job_id)
        self._queue.append((job_id, data))
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        return self._results.get(job_id)

    def process_next(self) -> dict | None:
        if not self._queue:
            return None
        job_id, data = self._queue.popleft()
        result = {"job_id": job_id, "data": data, "status": "completed"}
        self._results[job_id] = result
        return result

    def process_all(self) -> list[dict]:
        results = []
        while self._queue:
            results.append(self.process_next())
        return results