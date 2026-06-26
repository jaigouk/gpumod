import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # Create a lock to synchronize access to shared state
        self.lock = threading.Lock()

    def add_job(self, job_id, data):
        # Acquire lock before modifying shared state
        with self.lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # Acquire lock to ensure the check, retrieval, processing, 
        # and storage/deletion are atomic.
        with self.lock:
            if job_id not in self.jobs:
                return False

            data = self.jobs[job_id]

            # Execute the processor
            # Note: The lock is held during processing to prevent 
            # other threads from processing the same job or modifying 
            # the queue state concurrently.
            result = processor(data)

            # Store result and remove job from queue safely
            self.results[job_id] = result
            del self.jobs[job_id]

        return True

    def get_result(self, job_id):
        # Acquire lock for reading shared state
        with self.lock:
            return self.results.get(job_id)