import threading


class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        self._lock = threading.Lock()

    def add_job(self, job_id, data):
        with self._lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # Check if the job exists under lock to avoid race condition on read
        with self._lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs[job_id]

        # Process outside the lock to avoid holding it during potentially long work
        result = processor(data)

        # Write results and remove job under lock to ensure atomicity
        with self._lock:
            self.results[job_id] = result
            del self.jobs[job_id]
        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)