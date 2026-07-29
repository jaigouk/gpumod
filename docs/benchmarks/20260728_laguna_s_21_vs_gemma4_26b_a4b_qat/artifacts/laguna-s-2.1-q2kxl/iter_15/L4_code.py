import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        self.lock = threading.Lock()  # Added lock for synchronization

    def add_job(self, job_id, data):
        with self.lock:  # Acquire lock before modifying shared data
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        with self.lock:  # Acquire lock for entire critical section
            if job_id not in self.jobs:
                return False

            data = self.jobs[job_id]  # Read current data under lock

        # Process outside the lock to avoid holding it too long
        result = processor(data)

        with self.lock:  # Re-acquire lock to update results and delete job atomically
            # Double-check that job hasn't been processed already by another thread
            if job_id not in self.jobs:
                return False

            self.results[job_id] = result
            del self.jobs[job_id]

        return True

    def get_result(self, job_id):
        with self.lock:  # Acquire lock when reading results to ensure consistency
            return self.results.get(job_id)