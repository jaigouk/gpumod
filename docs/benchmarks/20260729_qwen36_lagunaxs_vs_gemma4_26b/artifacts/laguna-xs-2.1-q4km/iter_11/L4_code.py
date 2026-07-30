import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        self.lock = threading.Lock()  # Create a threading lock for synchronization

    def add_job(self, job_id, data):
        with self.lock:  # Acquire the lock for the entire operation
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        with self.lock:
            # Check if job exists and acquire it atomically under lock protection
            if job_id not in self.jobs:
                return False

            # Take ownership of the job to prevent re-processing
            data = self.jobs[job_id]
            del self.jobs[job_id]  # Immediately remove from queue

        # Process the job outside the lock to avoid blocking other threads
        result = processor(data)

        with self.lock:
            self.results[job_id] = result  # Store the result under lock
        return True

    def get_result(self, job_id):
        with self.lock:  # Ensure thread-safe access to results
            return self.results.get(job_id)