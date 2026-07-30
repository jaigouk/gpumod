import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # Initialize a lock to protect shared state
        self.lock = threading.Lock()

    def add_job(self, job_id, data):
        # Acquire lock to ensure thread-safe addition to the jobs dictionary
        with self.lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # Acquire lock to safely check existence and retrieve the job
        with self.lock:
            if job_id not in self.jobs:
                return False

            data = self.jobs[job_id]
            # Remove the job from the queue immediately to prevent race conditions
            # where multiple threads might pick up the same job.
            del self.jobs[job_id]

        # Execute the processor outside the lock to allow concurrency.
        # Note: If the processor crashes, the job is considered lost (removed from queue).
        result = processor(data)

        # Acquire lock to safely write the result
        with self.lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        # Acquire lock to safely read the result
        with self.lock:
            return self.results.get(job_id)