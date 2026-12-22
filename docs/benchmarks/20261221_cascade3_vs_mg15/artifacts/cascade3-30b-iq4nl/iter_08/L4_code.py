import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        self.lock = threading.Lock()
        self.processing_lock = threading.Lock()

    def add_job(self, job_id, data):
        with self.lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        with self.lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs[job_id]

        # Process outside the lock for better concurrency
        result = processor(data)

        with self.lock:
            self.results[job_id] = result
            if job_id in self.jobs:
                del self.jobs[job_id]
        return True

    def get_result(self, job_id):
        with self.lock:
            return self.results.get(job_id)