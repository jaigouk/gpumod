import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # FIX: Add a lock to protect shared state (self.jobs and self.results)
        self.lock = threading.Lock()

    def add_job(self, job_id, data):
        # FIX: Lock access to self.jobs to prevent race conditions during insertion
        with self.lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # FIX: Lock access to self.jobs to atomically check existence and remove the job.
        # This acts as a "claim" mechanism, ensuring only one thread processes a specific job.
        with self.lock:
            if job_id not in self.jobs:
                return False
            # Pop removes the job from the queue immediately. 
            # We do this inside the lock to prevent double-processing.
            data = self.jobs.pop(job_id)

        # Process the job outside the lock. This allows other threads to add 
        # new jobs or process other jobs while this one is running.
        result = processor(data)

        # FIX: Lock access to self.results to safely write the result.
        with self.lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        # FIX: Lock access to self.results to ensure consistent reads
        with self.lock:
            return self.results.get(job_id)