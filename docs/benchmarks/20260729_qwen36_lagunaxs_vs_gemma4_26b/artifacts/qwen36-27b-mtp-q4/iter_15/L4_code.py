import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # Initialize a lock to protect shared resources
        self.lock = threading.Lock()

    def add_job(self, job_id, data):
        # Acquire lock before modifying shared state
        with self.lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # Acquire lock to safely check and remove the job
        with self.lock:
            if job_id not in self.jobs:
                return False

            # Atomically remove the job from the queue to "claim" it.
            # This prevents other threads from seeing this job and processing it concurrently.
            data = self.jobs.pop(job_id)

        # Perform the actual processing outside the lock.
        # This allows other threads to add new jobs or process other jobs concurrently.
        result = processor(data)

        # Acquire lock again to safely store the result
        with self.lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        # Acquire lock to safely read shared state (optional but recommended for consistency)
        with self.lock:
            return self.results.get(job_id)