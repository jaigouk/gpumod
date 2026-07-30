import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # FIX: Initialize a lock to protect shared mutable state
        self.lock = threading.Lock()

    def add_job(self, job_id, data):
        # FIX: Acquire lock before modifying shared dictionary
        with self.lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # FIX: Acquire lock to ensure atomicity of the check, read, process, and update sequence.
        # This prevents multiple threads from processing the same job simultaneously.
        with self.lock:
            if job_id not in self.jobs:
                return False

            data = self.jobs[job_id]

            # We hold the lock during processing to prevent race conditions.
            # In a high-performance scenario where jobs are 'popped' immediately,
            # the lock could be released here, but that changes the logic 
            # (job would disappear from self.jobs while processing).
            result = processor(data)

            # FIX: Protected write to results
            self.results[job_id] = result

            # FIX: Protected deletion from jobs
            del self.jobs[job_id]

            return True

    def get_result(self, job_id):
        # FIX: Acquire lock for consistent read access
        with self.lock:
            return self.results.get(job_id)