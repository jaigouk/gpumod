from collections import deque


class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._jobs = {}
        self._results = {}

    def add_job(self, job_id: str, data: dict) -> str:
        if not isinstance(job_id, str) or not job_id:
            raise ValueError("job_id must be a non-empty string")
        if job_id in self._jobs or job_id in self._results:
            raise ValueError(f"duplicate job_id: {job_id}")

        self._jobs[job_id] = {"id": job_id, "data": dict(data), "status": "pending"}
        self._queue.append(job_id)
        self._process_pending()
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        result = self._results.get(job_id)
        return dict(result) if result is not None else None

    def _process_pending(self):
        while self._queue:
            job_id = self._queue.popleft()
            job = self._jobs.pop(job_id, None)
            if job is None:
                continue
            self._results[job_id] = {
                "job_id": job_id,
                "status": "completed",
                "data": dict(job["data"]),
            }