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
        with self._lock:
            if job_id not in self.jobs:
                return False

            data = self.jobs[job_id]

            # Release lock during processing to allow other threads to proceed
            # But we need to be careful - let's reconsider this approach

        # Process outside the lock to avoid holding it too long
        result = processor(data)

        with self._lock:
            # Check again in case another thread already processed this job
            if job_id not in self.jobs:
                return False

            self.results[job_id] = result
            del self.jobs[job_id]
            return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)