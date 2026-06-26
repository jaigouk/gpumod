import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # A lock to synchronize access to the shared dictionaries
        self.lock = threading.Lock()

    def add_job(self, job_id, data):
        with self.lock:
            self.jobs[job_id] = data
            return job_id

    def process_job(self, job_id, processor):
        data = None

        # Phase 1: Claim the job
        # We use a lock to check existence and remove the job atomically.
        # Removing it here ensures no other thread can pick up the same job.
        with self.lock:
            if job_id not in self.jobs:
                return False
            # .pop() retrieves the value and removes the key in one step
            data = self.jobs.pop(job_id)

        # Phase 2: Execute the processor
        # We do NOT hold the lock here. This allows multiple threads 
        # to run different processors concurrently.
        result = processor(data)

        # Phase 3: Store the result
        # Re-acquire the lock to update the shared results dictionary.
        with self.lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        with self.lock:
            return self.results.get(job_id)