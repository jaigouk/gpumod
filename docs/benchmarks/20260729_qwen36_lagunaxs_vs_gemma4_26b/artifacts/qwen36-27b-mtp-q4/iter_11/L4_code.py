import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # Initialize a lock to synchronize access to shared state
        self.lock = threading.Lock()

    def add_job(self, job_id, data):
        # Protect write access to shared state
        with self.lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # 1. Claim the job atomically
        # We must check existence and remove the job within the same lock acquisition
        # to prevent multiple threads from picking up the same job_id.
        with self.lock:
            if job_id not in self.jobs:
                return False

            # pop() removes the item and returns it. 
            # This safely handles the 'del' operation before processing starts.
            data = self.jobs.pop(job_id)

        # 2. Process the job
        # We perform the actual work OUTSIDE the lock.
        # If we held the lock here, it would block all other threads while computing.
        result = processor(data)

        # 3. Store the result safely
        with self.lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        # Protect read access to shared state
        with self.lock:
            return self.results.get(job_id)