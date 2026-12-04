import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        self.lock = threading.Lock()  # Lock to protect shared state

    def add_job(self, job_id, data):
        with self.lock:
            self.jobs[job_id] = data
            return job_id

    def process_job(self, job_id, processor):
        # Only hold the lock for checking and removing from jobs
        # so we don't block other operations during processing
        with self.lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs.pop(job_id)  # Atomically check and remove

        # Process outside the lock (can be long-running)
        result = processor(data)

        # Acquire lock again to write the result safely
        with self.lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        with self.lock:
            return self.results.get(job_id)