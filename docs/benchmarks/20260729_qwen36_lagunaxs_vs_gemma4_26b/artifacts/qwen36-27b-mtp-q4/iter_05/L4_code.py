import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # Initialize a lock to synchronize access to shared state
        self.lock = threading.Lock()

    def add_job(self, job_id, data):
        # Acquire lock before modifying the shared dictionary
        with self.lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # Acquire lock to ensure the check, read, and delete are atomic.
        # Note: In this specific implementation, the lock is held during 
        # processing because the job is removed from self.jobs only after 
        # processing is complete. This prevents other threads from picking 
        # up the same job_id while it is being processed.
        with self.lock:
            if job_id not in self.jobs:
                return False

            data = self.jobs[job_id]
            result = processor(data)

            # Safe to write and delete now because we hold the lock
            self.results[job_id] = result

            del self.jobs[job_id]
            return True

    def get_result(self, job_id):
        # Acquire lock to ensure we see the most recent write to results
        with self.lock:
            return self.results.get(job_id)