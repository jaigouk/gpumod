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
        # Check if job exists under lock to avoid race condition
        with self._lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs[job_id]
            # Remove the job before processing to prevent re-processing
            del self.jobs[job_id]

        # Process outside the lock to avoid holding the lock during potentially long work
        result = processor(data)

        with self._lock:
            self.results[job_id] = result
        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)