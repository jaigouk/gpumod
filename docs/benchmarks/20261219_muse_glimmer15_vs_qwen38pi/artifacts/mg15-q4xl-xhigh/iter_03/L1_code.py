from collections import deque
from __future__ import annotations


class JobQueue:
    def __init__(self):
        self._queue: deque = deque()
        self._jobs: dict = {}
        self._results: dict = {}
        self.queue = self._queue
        self.jobs = self._jobs
        self.results = self._results
        self.pending = self._queue

    def add_job(self, job_id: str, data: dict) -> str:
        self._queue.append((job_id, data))
        self._jobs[job_id] = data
        return job_id

    def process_next(self) -> str | None:
        if not self._queue:
            return None
        job_id, data = self._queue.popleft()
        self._results[job_id] = data
        return job_id

    def process_all(self) -> list[str]:
        processed: list[str] = []
        while self._queue:
            job_id = self.process_next()
            if job_id is not None:
                processed.append(job_id)
        return processed

    def process(self) -> list[str]:
        return self.process_all()

    def get_result(self, job_id: str) -> dict | None:
        return self._results.get(job_id)

    def __len__(self) -> int:
        return len(self._queue)

    def __contains__(self, job_id: str) -> bool:
        return job_id in self._jobs