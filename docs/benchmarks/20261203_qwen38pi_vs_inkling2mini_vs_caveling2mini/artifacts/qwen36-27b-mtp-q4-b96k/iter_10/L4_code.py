import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # Initialize a lock to protect shared state
        self.lock = threading.Lock()

    def add_job(self, job_id, data):
        # Protect the write to the jobs dictionary
        with self.lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # Acquire the lock to ensure atomic access to shared dictionaries.
        # This prevents race conditions where multiple threads might check, 
        # process, and write results for the same job simultaneously.
        with self.lock:
            # Check if job exists while holding the lock
            if job_id not in self.jobs:
                return False

            data = self.jobs[job_id]

            # Note: We hold the lock during processing to ensure the job 
            # remains in the queue until the result is successfully stored.
            # This preserves the original logic where the job is deleted 
            # only after successful processing.
            # (In a high-performance scenario, one might pop the job here 
            # to release the lock, but that would require handling job 
            # re-insertion on failure).
            result = processor(data)

            # Update results and remove job atomically
            self.results[job_id] = result
            del self.jobs[job_id]

        return True

    def get_result(self, job_id):
        # Protect reading from the results dictionary for consistency
        with self.lock:
            return self.results.get(job_id)