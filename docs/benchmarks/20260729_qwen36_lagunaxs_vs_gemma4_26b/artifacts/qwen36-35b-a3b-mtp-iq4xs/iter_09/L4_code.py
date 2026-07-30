import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # Initialize a lock to protect shared state
        self.lock = threading.Lock()

    def add_job(self, job_id, data):
        # Lock to ensure atomic update of self.jobs
        with self.lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # Lock to ensure atomic check-and-act and result writing
        with self.lock:
            if job_id not in self.jobs:
                return False

            data = self.jobs[job_id]

            # Note: In this implementation, the lock is held during processing.
            # This prevents multiple threads from processing the same job.
            # If high concurrency is required, the job should be removed 
            # (popped) from self.jobs before releasing the lock to process.
            result = processor(data)

            # Fix for the specific bug mentioned: 
            # Writing to results is now protected by the lock.
            self.results[job_id] = result

            del self.jobs[job_id]

        return True

    def get_result(self, job_id):
        # Lock to ensure safe read of self.results
        with self.lock:
            return self.results.get(job_id)