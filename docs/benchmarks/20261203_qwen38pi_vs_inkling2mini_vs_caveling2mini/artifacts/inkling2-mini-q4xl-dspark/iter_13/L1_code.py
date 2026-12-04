from collections import deque


class JobQueue:
    """A basic FIFO job queue.

    Jobs are stored internally when added and are processed in the order
    they were added. Results are available once a job has been processed.
    """

    def __init__(self):
        self._queue = deque()  # pending job ids, oldest first
        self._jobs = {}        # job_id -> job record

    def add_job(self, job_id: str, data: dict) -> str:
        if job_id in self._jobs:
            raise ValueError(f"Job ID '{job_id}' already exists")
        self._jobs[job_id] = {
            "job_id": job_id,
            "data": dict(data),
            "status": "pending",
            "result": None,
        }
        self._queue.append(job_id)
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        job = self._jobs.get(job_id)
        if job is None:
            return None
        if job["status"] != "completed":
            self._process_until(job_id)
        return self._jobs[job_id]["result"]

    def _process_until(self, target_job_id: str) -> None:
        # Process pending jobs in FIFO order until the target job is done
        while self._queue:
            head_id = self._queue[0]
            head = self._jobs[head_id]
            head["result"] = {
                "job_id": head_id,
                "data": head["data"],
                "status": "completed",
            }
            head["status"] = "completed"
            self._queue.popleft()
            if head_id == target_job_id:
                break