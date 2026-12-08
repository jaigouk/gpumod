from __future__ import annotations

from collections import deque


class JobQueue:
    def __init__(self) -> None:
        self._queue = deque()
        self._results = {}
        self._job_ids = set()
        self._processing_order = []

    def add_job(self, job_id: str, data: dict) -> str:
        self._job_ids.add(job_id)
        self._queue.append((job_id, data))
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        if job_id not in self._job_ids:
            return None

        while self._queue:
            current_id, data = self._queue.popleft()
            self._processing_order.append(current_id)
            self._results[current_id] = self._process_job(current_id, data)

            if current_id == job_id:
                break

        return self._results.get(job_id)

    def _process_job(self, job_id: str, data: dict) -> dict:
        return dict(data)