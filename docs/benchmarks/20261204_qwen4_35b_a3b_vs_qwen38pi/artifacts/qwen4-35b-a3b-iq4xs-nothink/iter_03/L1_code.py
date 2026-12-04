from collections import deque


class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._results = {}
        self._jobs = {}

    def add_job(self, job_id: str, data: dict) -> str:
        if job_id in self._jobs:
            raise ValueError(f"Job with id '{job_id}' already exists")
        job = {"job_id": job_id, "data": data, "status": "pending"}
        self._queue.append(job)
        self._jobs[job_id] = job
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        if job_id not in self._jobs:
            return None
        job = self._jobs[job_id]
        if job["status"] == "completed":
            return {"job_id": job_id, "data": job["data"], "result": job.get("result")}
        return None

    def process_next(self) -> dict | None:
        if not self._queue:
            return None
        job = self._queue.popleft()
        job["status"] = "completed"
        job["result"] = {"processed": True}
        return job

    def process_all(self):
        while self._queue:
            self.process_next()

    def pending_count(self) -> int:
        return len(self._queue)


queue = JobQueue()
job_id = queue.add_job("job1", {"task": "process_data"})
print(f"Added job: {job_id}")
print(f"Result before processing: {queue.get_result('job1')}")

queue.process_next()
print(f"Result after processing: {queue.get_result('job1')}")

queue.add_job("job2", {"task": "another_task"})
queue.add_job("job3", {"task": "third_task"})
queue.process_all()
print(f"All pending: {queue.pending_count()}")
print(f"Job2 result: {queue.get_result('job2')}")
print(f"Job3 result: {queue.get_result('job3')}")