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
        # Check if job exists under lock
        with self._lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs[job_id]

        # Process the job outside the lock to avoid holding it during potentially long processing
        result = processor(data)

        # Store result and remove job under lock
        with self._lock:
            self.results[job_id] = result
            del self.jobs[job_id]

        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)