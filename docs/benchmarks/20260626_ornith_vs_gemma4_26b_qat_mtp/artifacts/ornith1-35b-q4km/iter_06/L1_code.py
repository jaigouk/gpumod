class JobQueue:
    def __init__(self):
        self._jobs = {}
        self._queue = []

    def add_job(self, job_id: str, data: dict) -> str:
        self._jobs[job_id] = data
        self._queue.append(job_id)
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        return self._jobs.get(job_id)