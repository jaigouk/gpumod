import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # Initialize a lock to synchronize access to shared state
        self.lock = threading.Lock()

    def add_job(self, job_id, data):
        # Acquire lock before modifying shared dictionary
        with self.lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # Acquire lock to ensure atomicity of the check-process-update sequence
        with self.lock:
            if job_id not in self.jobs:
                return False

            data = self.jobs[job_id]

            # Note: In a high-performance scenario, you might want to release the lock
            # before calling processor(data) to allow other threads to add jobs.
            # However, doing so safely would require changing the logic (e.g., popping 
            # the job immediately) to prevent double-processing. 
            # Holding the lock here is the safest direct fix for the race condition.
            result = processor(data)

            # These operations are now protected from concurrent access
            self.results[job_id] = result
            del self.jobs[job_id]
            return True

    def get_result(self, job_id):
        # Acquire lock to ensure consistent read
        with self.lock:
            return self.results.get(job_id)