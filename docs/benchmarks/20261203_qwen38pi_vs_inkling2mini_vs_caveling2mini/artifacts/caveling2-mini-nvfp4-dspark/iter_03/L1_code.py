from collections import deque


class JobQueue:
    def __init__(self):
        self._pending = deque()
        self._results = {}

    def add_job(self, job_id: str, data: dict) -> str:
        if job_id in self._results or any(jid == job_id for jid, _ in self._pending):
            raise ValueError(f"duplicate job_id: {job_id}")
        self._pending.append((job_id, data))
        self._process_pending()
        return job_id

    def get_result(self, job_id: str):
        return self._results.get(job_id)

    def _process_pending(self):
        while self._pending:
            job_id, data = self._pending.popleft()
            self._results[job_id] = {"status": "completed", "data": data}