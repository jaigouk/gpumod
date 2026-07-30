import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        self.lock = threading.Lock()  # Initialize the lock for thread safety

    def add_job(self, job_id, data):
        # Acquire lock to ensure thread-safe write to shared dictionary
        with self.lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # Acquire lock to safely check existence and retrieve the job.
        # We use pop() to atomically retrieve the data and remove the job 
        # from the queue. This prevents race conditions where multiple threads 
        # might try to process the same job or delete it unexpectedly.
        with self.lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs.pop(job_id)

        # Process the job outside the lock. This allows other threads 
        # to add or process other jobs concurrently without blocking.
        result = processor(data)

        # Acquire lock again to safely write the result to the shared dictionary
        with self.lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        # Acquire lock to ensure thread-safe read of the results dictionary
        with self.lock:
            return self.results.get(job_id)