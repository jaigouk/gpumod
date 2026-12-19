from collections import deque


class JobQueue:
    def __init__(self):
        self.queue = deque()
        self.jobs = {}
        self.results = {}
        self._processed_order = []

    def add_job(self, job_id: str, data: dict) -> str:
        if job_id in self.jobs or job_id in self.results:
            raise ValueError(f"Duplicate job_id: {job_id}")
        job = {"job_id": job_id, "data": data, "status": "pending"}
        self.queue.append(job)
        self.jobs[job_id] = job
        self.process_all()
        return job_id

    def process_next(self) -> dict | None:
        if not self.queue:
            return None
        job = self.queue.popleft()
        result = {
            "job_id": job["job_id"],
            "data": job["data"],
            "status": "completed",
        }
        job["status"] = "completed"
        self.results[job["job_id"]] = result
        self._processed_order.append(job["job_id"])
        return result

    def process_all(self) -> None:
        while self.queue:
            self.process_next()

    def get_result(self, job_id: str) -> dict | None:
        if job_id in self.results:
            return self.results[job_id]
        return None