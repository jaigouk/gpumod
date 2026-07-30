import collections

class JobQueue:
    def __init__(self):
        self._queue = collections.deque()
        self._job_data = {}
        self._results = {}

    def add_job(self, job_id: str, data: dict) -> str:
        self._queue.append(job_id)
        self._job_data[job_id] = data
        return job_id

    def get_result(self, job_id: str):
        return self._results.get(job_id)