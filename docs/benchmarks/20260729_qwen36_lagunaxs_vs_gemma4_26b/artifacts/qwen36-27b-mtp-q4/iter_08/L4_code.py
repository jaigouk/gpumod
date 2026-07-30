import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # Initialize a lock to synchronize access to shared state
        self.lock = threading.Lock()

    def add_job(self, job_id, data):
        # Acquire lock before modifying the shared jobs dictionary
        with self.lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # Acquire lock to ensure atomic check, read, write, and delete operations.
        # This prevents multiple threads from processing the same job simultaneously
        # or interfering with each other's writes to self.results.
        with self.lock:
            if job_id not in self.jobs:
                return False

            data = self.jobs[job_id]

            # Note: Holding the lock during processing ensures the job remains 
            # in self.jobs and isn't modified by other threads (e.g., via add_job)
            # until the result is saved. 
            result = processor(data)

            self.results[job_id] = result
            del self.jobs[job_id]

        return True

    def get_result(self, job_id):
        # Acquire lock to safely read from the shared results dictionary
        with self.lock:
            return self.results.get(job_id)