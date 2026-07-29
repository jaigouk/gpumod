import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        self.lock = threading.Lock()  # Lock to protect shared data structures

    def add_job(self, job_id, data):
        with self.lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        with self.lock:
            if job_id not in self.jobs:
                return False

            data = self.jobs[job_id]

        # Process outside the lock to maintain concurrency
        result = processor(data)

        with self.lock:
            # Double-check that the job hasn't been deleted by another thread
            if job_id not in self.jobs:
                return False

            self.results[job_id] = result
            del self.jobs[job_id]
        return True

    def get_result(self, job_id):
        with self.lock:
            return self.results.get(job_id)