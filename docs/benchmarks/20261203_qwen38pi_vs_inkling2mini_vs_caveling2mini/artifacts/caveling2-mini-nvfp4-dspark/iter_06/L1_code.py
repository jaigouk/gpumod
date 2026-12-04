from collections import deque


class JobQueue:
    def __init__(self):
        self._pending = deque()
        self._results = {}
        self._counter = 0

    def add_job(self, job_id: str, data: dict) -> str:
        job_id = self._unique_id(job_id)
        self._pending.append({"job_id": job_id, "data": dict(data)})
        return job_id

    def get_result(self, job_id: str):
        return self._results.get(job_id)

    def process_next(self):
        if not self._pending:
            return None
        job = self._pending.popleft()
        self._results[job["job_id"]] = {
            "job_id": job["job_id"],
            "status": "completed",
            "data": job["data"],
        }
        return job["job_id"]

    def process_all(self):
        while self._pending:
            self.process_next()

    def _unique_id(self, job_id: str) -> str:
        candidate = job_id
        while candidate in self._results or any(
            j["job_id"] == candidate for j in self._pending
        ):
            self._counter += 1
            candidate = f"{job_id}_{self._counter}"
        return candidate