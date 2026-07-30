import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        self.lock = threading.Lock()  # Initialize the lock for synchronization.

    def add_job(self, job_id, data):
        with self.lock:  # Ensure atomic updates to jobs.
            self.jobs[job_id] = data
            return job_id

    def process_job(self, job_id, processor):
        with self.lock:
            # Check existence and retrieve/modify the job atomically.
            if job_id not in self.jobs:
                return False
            data = self.jobs[job_id]
            del self.jobs[job_id]  # Remove job from the queue to prevent re-entry.

        # Process the job outside of the lock to avoid blocking during computation.
        result = processor(data)

        with self.lock:  # Safely store the result.
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        with self.lock:  # Ensure thread-safe read access to results.
            return self.results.get(job_id)