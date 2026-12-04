from collections import deque


class JobQueue:
    def __init__(self):
        self._jobs = deque()
        self._results = {}

    def add_job(self, job_id: str, data: dict) -> str:
        self._jobs.append({"job_id": job_id, "data": data})
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        return self._results.get(job_id)

    def process_next(self) -> str | None:
        """Process the next job in the queue. Returns the processed job_id."""
        if not self._jobs:
            return None
        job = self._jobs.popleft()
        self._results[job["job_id"]] = {"status": "completed", "data": job["data"]}
        return job["job_id"]

    def process_all(self) -> list[str]:
        """Process all jobs in the queue. Returns list of processed job_ids."""
        processed = []
        while self._jobs:
            processed.append(self.process_next())
        return processed

    def __len__(self) -> int:
        return len(self._jobs)


queue = JobQueue()
job_id = queue.add_job("job1", {"task": "process_data"})
queue.process_next()
result = queue.get_result("job1")