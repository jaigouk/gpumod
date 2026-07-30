import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # Initialize a lock to synchronize access to shared state
        self.lock = threading.Lock()

    def add_job(self, job_id, data):
        # Lock ensures that adding a job is atomic
        with self.lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # Lock to safely check for the job and remove it from the queue
        with self.lock:
            if job_id not in self.jobs:
                return False
            # pop() atomically retrieves the data and removes it from the dict.
            # This prevents another thread from processing the same job_id concurrently.
            data = self.jobs.pop(job_id)

        # Process the job outside the lock. 
        # This allows other threads to add or process different jobs while this one runs.
        result = processor(data)

        # Lock to safely write the result to the results dictionary
        with self.lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        # Lock to safely read the result
        with self.lock:
            return self.results.get(job_id)