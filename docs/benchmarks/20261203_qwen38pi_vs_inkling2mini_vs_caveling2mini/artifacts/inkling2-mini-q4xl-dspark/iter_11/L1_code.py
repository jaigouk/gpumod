from collections import deque


class JobQueue:
    def __init__(self):
        self._pending = deque()
        self._ids = set()
        self._results = {}

    def add_job(self, job_id: str, data: dict) -> str:
        if job_id in self._ids:
            raise ValueError(f"Duplicate job_id: {job_id}")
        self._ids.add(job_id)
        self._pending.append({"job_id": job_id, "data": data})
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        return self._results.get(job_id)

    def process_next(self):
        if not self._pending:
            return None
        job = self._pending.popleft()
        result = {
            "job_id": job["job_id"],
            "status": "completed",
            "data": job["data"],
        }
        self._results[job["job_id"]] = result
        return result

    def process_all(self):
        results = []
        while self._pending:
            results.append(self.process_next())
        return results

    def pending_count(self):
        return len(self._pending)