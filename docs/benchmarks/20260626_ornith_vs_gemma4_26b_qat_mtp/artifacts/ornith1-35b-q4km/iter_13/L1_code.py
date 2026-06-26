import collections
from typing import Optional

class JobQueue:
    def __init__(self):
        self._jobs = collections.OrderedDict()
        self._results = {}

    def add_job(self, job_id: str, data: dict) -> str:
        if job_id in self._jobs:
            raise ValueError(f"Job with id '{job_id}' already exists.")
        self._jobs[job_id] = data
        return job_id

    def get_result(self, job_id: str) -> Optional[dict]:
        return self._results.get(job_id)