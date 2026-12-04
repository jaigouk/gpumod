from collections import deque

class JobQueue:
    def __init__(self):
        self._pending = deque()
        self._results = {}

    def add_job(self, job_id: str, data: dict) -> str:
        existing = {job["job_id"] for job in self._pending}
        existing.update(self._results)
        base = job_id
        counter = 2
        candidate = job_id
        while candidate in existing:
            candidate = f"{base}-{counter}"
            counter += 1
        self._pending.append({"job_id": candidate, "data": data})
        return candidate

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
        while self._pending:
            self.process_next()

    def get_result(self, job_id: str):
        return self._results.get(job_id)