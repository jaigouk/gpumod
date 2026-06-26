import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # Initialize a lock to synchronize access to shared state
        self.lock = threading.Lock()

    def add_job(self, job_id, data):
        # Lock ensures only one thread modifies the jobs dict at a time
        with self.lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        with self.lock:
            if job_id not in self.jobs:
                return False

            # pop() retrieves the data AND removes it from the dictionary atomically.
            # This prevents a race condition where multiple threads try to process 
            # the same job_id.
            data = self.jobs.pop(job_id)

        # Process the data outside the lock. 
        # This allows other threads to pick up new jobs while this one is processing.
        # (Note: If processor is CPU-bound or I/O-bound, this is crucial for performance).
        result = processor(data)

        # Lock again to safely write the result to the results dictionary
        with self.lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        # Lock ensures we get a consistent read of the results
        with self.lock:
            return self.results.get(job_id)