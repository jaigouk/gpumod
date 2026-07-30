import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # FIX: Initialize a lock to protect shared state
        self.lock = threading.Lock()

    def add_job(self, job_id, data):
        # FIX: Acquire lock before modifying shared state
        with self.lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # FIX: Acquire lock to ensure atomicity of check-process-delete sequence
        with self.lock:
            if job_id not in self.jobs:
                return False

            data = self.jobs[job_id]

            # Note: In a high-performance system, you might run processor(data) 
            # outside the lock to allow concurrency. However, to strictly fix 
            # the race condition in this specific logic flow (where deletion 
            # happens after processing), we must hold the lock to prevent 
            # other threads from picking up the same job_id (TOCTOU bug).
            result = processor(data)

            self.results[job_id] = result
            del self.jobs[job_id]
            return True

    def get_result(self, job_id):
        # FIX: Acquire lock before reading shared state
        with self.lock:
            return self.results.get(job_id)