import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        self.lock = threading.Lock()  # Add a lock for thread safety

    def add_job(self, job_id, data):
        with self.lock:  # Acquire lock when modifying shared state
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        with self.lock:  # Acquire lock for the entire processing operation
            if job_id not in self.jobs:
                return False

            data = self.jobs[job_id]

            # Remove from jobs dictionary atomically while still processing later
            del self.jobs[job_id]

        # Perform the actual processing outside the lock to avoid blocking
        result = processor(data)

        with self.lock:  # Acquire lock when writing results
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        with self.lock:  # Acquire lock when reading shared state
            return self.results.get(job_id)