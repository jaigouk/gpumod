import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # Initialize a lock to protect shared state
        self.lock = threading.Lock()

    def add_job(self, job_id, data):
        # Acquire lock to safely add to the jobs dictionary
        with self.lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # Acquire lock to ensure thread-safe access to self.jobs and self.results.
        # This prevents race conditions where multiple threads might process the 
        # same job simultaneously or corrupt the dictionaries during concurrent writes.
        with self.lock:
            if job_id not in self.jobs:
                return False

            data = self.jobs[job_id]

            # Process the job. 
            # Note: The lock is held during processor execution. This serializes 
            # job processing but ensures correctness and preserves the original logic 
            # where the job remains in self.jobs until successfully processed (enabling retries).
            result = processor(data)

            self.results[job_id] = result
            del self.jobs[job_id]
            return True

    def get_result(self, job_id):
        # Reading from a dictionary is generally atomic in Python, but locking 
        # here ensures consistency if results are being written to concurrently.
        with self.lock:
            return self.results.get(job_id)