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
        # FIX: Acquire lock to safely check existence and read data
        with self.lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs[job_id]

        # Process the job. 
        # Note: We release the lock here to allow other threads to add/process 
        # other jobs while this CPU-intensive task runs.
        result = processor(data)

        # FIX: Acquire lock again to safely write result and delete job
        with self.lock:
            self.results[job_id] = result
            # Check if the job still exists to prevent deleting a newly added job 
            # with the same ID that might have been added while we were processing.
            if job_id in self.jobs:
                del self.jobs[job_id]
        return True

    def get_result(self, job_id):
        # FIX: Acquire lock when reading shared state
        with self.lock:
            return self.results.get(job_id)