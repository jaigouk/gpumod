from collections import deque

class JobQueue:
    def __init__(self):
        self._pending = deque()   # (job_id, data), FIFO
        self._results = {}        # job_id -> result dict
        self._known_ids = set()

    def add_job(self, job_id: str, data: dict) -> str:
        if job_id in self._known_ids:
            raise ValueError(f"Duplicate job_id: {job_id!r}")
        self._known_ids.add(job_id)
        self._pending.append((job_id, dict(data)))
        return job_id

    def process_next(self):
        if not self._pending:
            return None
        job_id, data = self._pending.popleft()
        self._results[job_id] = {
            "job_id": job_id,
            "status": "completed",
            "data": data,
        }
        return job_id

    def process_all(self):
        while self._pending:
            self.process_next()

    def get_result(self, job_id: str):
        result = self._results.get(job_id)
        return dict(result) if result is not None else None