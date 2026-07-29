import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        self.lock = threading.Lock()

    def add_job(self, job_id, data):
        with self.lock:
            if job_id in self.jobs:
                return False
            self.jobs[job_id] = data
            return True

    def process_job(self, job_id, processor):
        with self.lock:
            if job_id not in self.jobs:
                return False

            data = self.jobs[job_id]

        # Process outside of lock to avoid blocking others unnecessarily
        result = processor(data)

        with self.lock:
            # Double-check that job is still in queue (could have been processed by another thread)
            if job_id not in self.jobs:
                return False

            self.results[job_id] = result
            del self.jobs[job_id]

        return True

    def get_result(self, job_id):
        with self.lock:
            return self.results.get(job_id)