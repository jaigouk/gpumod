from collections import deque


class JobQueue:
    def __init__(self) -> None:
        self._pending: deque[str] = deque()
        self._jobs: dict[str, dict] = {}
        self._results: dict[str, dict] = {}

    def add_job(self, job_id: str, data: dict) -> str:
        if job_id in self._jobs or job_id in self._results:
            raise ValueError(f"Job with id '{job_id}' already exists")
        self._jobs[job_id] = data
        self._pending.append(job_id)
        return job_id

    def process_next_job(self) -> dict | None:
        if not self._pending:
            return None
        job_id = self._pending.popleft()
        data = self._jobs.pop(job_id)
        result = {"job_id": job_id, "status": "completed", "data": data}
        self._results[job_id] = result
        return result

    def get_result(self, job_id: str) -> dict | None:
        return self._results.get(job_id)