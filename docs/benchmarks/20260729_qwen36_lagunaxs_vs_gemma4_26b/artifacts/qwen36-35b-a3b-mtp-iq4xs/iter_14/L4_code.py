import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # Initialize a lock to protect shared state
        self.lock = threading.Lock()

    def add_job(self, job_id, data):
        # Lock to ensure thread-safe addition of jobs
        with self.lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # Lock to safely check existence and remove the job from the queue.
        # Using pop() atomically retrieves the data and removes it, 
        # ensuring only one thread processes a specific job_id.
        with self.lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs.pop(job_id)

        # Perform the actual processing outside the lock to allow concurrency.
        # Other threads can now add jobs or process different jobs.
        result = processor(data)

        # Lock to safely store the result
        with self.lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        # Lock to safely read the result
        with self.lock:
            return self.results.get(job_id)