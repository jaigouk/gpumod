import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # Initialize a lock to synchronize access to shared state
        self.lock = threading.Lock()

    def add_job(self, job_id, data):
        # Lock when modifying the jobs dictionary
        with self.lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # 1. Acquire lock to atomically check and remove the job.
        # This ensures that only one thread can pick up and process a specific job_id.
        with self.lock:
            if job_id not in self.jobs:
                return False

            # Remove the job from the queue immediately. 
            # Using pop() retrieves the value and removes the key atomically.
            data = self.jobs.pop(job_id)

        # 2. Process the job OUTSIDE the lock.
        # Holding the lock during processing would block other threads 
        # from adding jobs or retrieving results unnecessarily.
        result = processor(data)

        # 3. Acquire lock to safely write the result.
        with self.lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        # Lock when reading shared state to ensure consistency
        with self.lock:
            return self.results.get(job_id)