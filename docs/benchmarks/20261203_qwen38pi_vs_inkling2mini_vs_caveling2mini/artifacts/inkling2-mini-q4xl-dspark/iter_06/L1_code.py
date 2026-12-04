from collections import deque


class JobQueue:
    def __init__(self) -> None:
        self._queue: deque = deque()
        self._records: dict = {}

    def add_job(self, job_id: str, data: dict) -> str:
        if job_id in self._records:
            raise ValueError(f"Job '{job_id}' already exists")
        self._queue.append(job_id)
        self._records[job_id] = {
            "job_id": job_id,
            "data": data,
            "status": "pending",
            "result": None,
        }
        return job_id

    def process_next(self) -> str | None:
        if not self._queue:
            return None
        job_id = self._queue.popleft()
        record = self._records[job_id]
        record["status"] = "completed"
        record["result"] = {
            "job_id": job_id,
            "data": record["data"],
            "status": "completed",
        }
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        record = self._records.get(job_id)
        if record is None or record["status"] != "completed":
            return None
        return record["result"]