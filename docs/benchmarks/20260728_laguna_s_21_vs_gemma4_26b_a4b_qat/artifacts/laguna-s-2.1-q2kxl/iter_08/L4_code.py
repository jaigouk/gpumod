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
        # Check and get data atomically to prevent race condition
        with self.lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs[job_id]

        # Process outside the lock to allow concurrent processing
        result = processor(data)

        # Update results and remove job atomically
        with self.lock:
            # Double-check that job wasn't already processed by another thread
            if job_id in self.jobs:
                self.results[job_id] = result
                del self.jobs[job_id]
        return True

    def get_result(self, job_id):
        with self.lock:
            return self.results.get(job_id)