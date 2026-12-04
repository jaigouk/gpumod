from collections import deque


class JobQueue:
    def __init__(self):
        self._jobs = deque()
        self._results = {}

    def add_job(self, job_id: str, data: dict) -> str:
        if job_id in self._results:
            raise ValueError(f"Job ID '{job_id}' already exists")
        if any(jid == job_id for jid, _ in self._jobs):
            raise ValueError(f"Job ID '{job_id}' already exists")
        self._jobs.append((job_id, data))
        return job_id

    def process_next(self) -> str | None:
        """Process the next job in FIFO order. Returns the completed job_id, or None if empty."""
        if not self._jobs:
            return None
        job_id, data = self._jobs.popleft()
        self._results[job_id] = {
            "job_id": job_id,
            "status": "completed",
            "data": data,
        }
        return job_id

    def process_all(self) -> None:
        """Process all pending jobs in FIFO order."""
        while self._jobs:
            self.process_next()

    def get_result(self, job_id: str) -> dict | None:
        result = self._results.get(job_id)
        return dict(result) if result is not None else None

    def __len__(self) -> int:
        return len(self._jobs)