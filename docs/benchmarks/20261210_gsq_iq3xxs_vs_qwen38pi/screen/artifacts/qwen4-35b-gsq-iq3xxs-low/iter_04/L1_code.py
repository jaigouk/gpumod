from collections import deque, OrderedDict
from typing import Deque, Dict, Optional


class Job:
    __slots__ = ("job_id", "data", "result")

    def __init__(self, job_id: str, data: dict):
        self.job_id = job_id
        self.data = data
        self.result: Optional[dict] = None


class JobQueue:
    def __init__(self):
        self._pending: Deque[Job] = deque()
        self._jobs: "OrderedDict[str, Job]" = OrderedDict()

    def add_job(self, job_id: str, data: dict) -> str:
        if job_id in self._jobs:
            raise ValueError(f"Duplicate job_id: {job_id}")
        job = Job(job_id, data)
        self._pending.append(job)
        self._jobs[job_id] = job
        return job_id

    def next_job(self) -> Optional[Job]:
        """Pop the next job in FIFO order (does not execute it)."""
        if not self._pending:
            return None
        return self._pending.popleft()

    def mark_complete(self, job_id: str, result: dict) -> None:
        job = self._jobs.get(job_id)
        if job is None:
            raise KeyError(f"Unknown job_id: {job_id}")
        job.result = result

    def get_result(self, job_id: str) -> Optional[dict]:
        job = self._jobs.get(job_id)
        return job.result if job else None

    def is_pending(self, job_id: str) -> bool:
        return any(job.job_id == job_id for job in self._pending)

    def __len__(self) -> int:
        return len(self._jobs)


def run(queue: JobQueue, handler):
    """Process every pending job with `handler(job) -> dict`, in FIFO order."""
    while True:
        job = queue.next_job()
        if job is None:
            break
        queue.mark_complete(job.job_id, handler(job))


if __name__ == "__main__":
    q = JobQueue()

    def handler(job: Job) -> dict:
        return {"job_id": job.job_id, "status": "done", "echo": job.data}

    q.add_job("job1", {"task": "process_data"})
    q.add_job("job2", {"task": "summarize"})

    run(q, handler)

    print(q.get_result("job1"))
    print(q.get_result("job2"))
    print(q.get_result("missing"))