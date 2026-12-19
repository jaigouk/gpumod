from collections import deque


class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._jobs = {}
        self._results = {}

    def add_job(self, job_id: str, data: dict) -> str:
        self._queue.append((job_id, data))
        self._jobs[job_id] = data
        return job_id

    def _process_job(self, job_id: str, data: dict) -> dict:
        result = {
            "job_id": job_id,
            "data": data,
            "status": "completed",
        }
        self._results[job_id] = result
        return result

    def _process_until(self, job_id: str) -> None:
        while self._queue:
            current_id, current_data = self._queue[0]
            self._queue.popleft()
            self._process_job(current_id, current_data)
            if current_id == job_id:
                break

    def process_all(self) -> None:
        while self._queue:
            job_id, data = self._queue.popleft()
            self._process_job(job_id, data)

    def get_result(self, job_id: str) -> dict | None:
        if job_id in self._results:
            return self._results[job_id]
        if job_id not in self._jobs:
            return None
        self._process_until(job_id)
        return self._results.get(job_id)