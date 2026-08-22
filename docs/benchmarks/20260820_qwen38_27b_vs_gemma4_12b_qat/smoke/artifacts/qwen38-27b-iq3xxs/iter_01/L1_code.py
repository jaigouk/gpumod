from collections import deque


class JobQueue:
    def __init__(self) -> None:
        self._queue: deque = deque()
        self._results: dict = {}
        self._pending: set = set()

    def add_job(self, job_id: str, data: dict) -> str:
        self._queue.append((job_id, data))
        self._pending.add(job_id)
        return job_id

    def _process_until(self, job_id: str) -> None:
        while self._queue:
            current_job_id, data = self._queue.popleft()
            self._results[current_job_id] = {
                "job_id": current_job_id,
                "status": "completed",
                "data": data,
            }
            self._pending.discard(current_job_id)
            if current_job_id == job_id:
                break

    def get_result(self, job_id: str) -> dict | None:
        if job_id in self._results:
            return self._results[job_id]

        if job_id in self._pending:
            self._process_until(job_id)

        return self._results.get(job_id)