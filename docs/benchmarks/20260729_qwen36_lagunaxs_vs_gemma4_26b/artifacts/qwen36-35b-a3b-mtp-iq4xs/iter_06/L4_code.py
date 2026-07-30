import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # Initialize a lock to synchronize access to shared state
        self.lock = threading.Lock()

    def add_job(self, job_id, data):
        # Lock to safely add jobs to the queue
        with self.lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # Lock to atomically check for the job and remove it from the queue.
        # This prevents multiple threads from picking up and processing the same job_id.
        with self.lock:
            if job_id not in self.jobs:
                return False
            # Retrieve and remove the job in one step while holding the lock
            data = self.jobs.pop(job_id)

        # Process the job outside the lock. 
        # Holding the lock during processing would block other threads unnecessarily.
        result = processor(data)

        # Lock to safely store the result in the results dictionary
        with self.lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        # Lock to safely read the result
        with self.lock:
            return self.results.get(job_id)