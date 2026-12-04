from collections import deque


class JobQueue:
    def __init__(self) -> None:
        self._queue = deque()
        self._jobs = {}
        self._results = {}

    def add_job(self, job_id: str, data: dict) -> str:
        if job_id in self._jobs or job_id in self._results:
            raise ValueError(f"Job ID '{job_id}' already exists")
        self._queue.append(job_id)
        self._jobs[job_id] = {
            "job_id": job_id,
            "data": data,
            "status": "pending",
        }
        return job_id

    def process_next(self) -> str | None:
        if not self._queue:
            return None
        job_id = self._queue.popleft()
        job = self._jobs.pop(job_id)
        job["status"] = "completed"
        self._results[job_id] = {
            "job_id": job_id,
            "status": "completed",
            "data": job["data"],
        }
        return job_id

    def process_all(self) -> list:
        processed = []
        while self._queue:
            processed.append(self.process_next())
        return processed

    def get_result(self, job_id: str) -> dict | None:
        result = self._results.get(job_id)
        return dict(result) if result is not None else None

    def __len__(self) -> int:
        return len(self._queue)

    def is_empty(self) -> bool:
        return len(self._queue) == 0