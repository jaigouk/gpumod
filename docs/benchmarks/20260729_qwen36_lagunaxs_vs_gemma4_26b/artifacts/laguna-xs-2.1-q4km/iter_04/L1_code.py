import collections

class JobQueue:
    def __init__(self):
        self._queue = collections.deque()
        self._jobs = {}

    def add_job(self, job_id: str, data: dict) -> str:
        if job_id in self._jobs:
            raise ValueError("Job ID already exists")
        self._queue.append(job_id)
        self._jobs[job_id] = {"data": data, "result": None}
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        if job_id not in self._jobs:
            return None
        return self._jobs[job_id].get("result")

    # Note: To process jobs and store results, an external method (not part of requirements) would be needed