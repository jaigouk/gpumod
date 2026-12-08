from collections import deque

class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._jobs = {}
        self._results = {}

    def _process_job(self, job_id: str, data: dict) -> dict:
        return dict(data)

    def add_job(self, job_id: str, data: dict) -> str:
        if job_id in self._results:
            del self._results[job_id]
        if job_id not in self._jobs:
            self._queue.append(job_id)
        self._jobs[job_id] = data
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        if job_id in self._results:
            return self._results[job_id]
        if job_id not in self._jobs:
            return None

        while self._queue:
            current_id = self._queue.popleft()
            data = self._jobs.pop(current_id, None)
            if data is None:
                continue

            result = self._process_job(current_id, data)
            self._results[current_id] = result

            if current_id == job_id:
                return result

        return None

    def process_next(self) -> str | None:
        while self._queue:
            current_id = self._queue.popleft()
            data = self._jobs.pop(current_id, None)
            if data is None:
                continue

            self._results[current_id] = self._process_job(current_id, data)
            return current_id

        return None