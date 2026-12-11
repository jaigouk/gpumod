import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        self.lock = threading.Lock()

    def add_job(self, job_id, data):
        with self.lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        with self.lock:
            if job_id not in self.jobs:
                return False

            data = self.jobs[job_id]

        # Perform the processing outside the lock to avoid holding it during potentially long operations
        result = processor(data)

        with self.lock:
            # Check again that the job still exists and hasn't been processed by another thread
            if job_id not in self.jobs:
                return False

            self.results[job_id] = result
            del self.jobs[job_id]

        return True

    def get_result(self, job_id):
        with self.lock:
            return self.results.get(job_id)