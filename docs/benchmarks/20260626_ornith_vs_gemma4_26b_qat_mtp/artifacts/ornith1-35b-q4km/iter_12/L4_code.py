import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # Initialize a lock to protect shared state
        self.lock = threading.Lock()

    def add_job(self, job_id, data):
        # Acquire lock before modifying shared state
        with self.lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # Acquire lock to ensure the entire check-process-store-delete
        # sequence is atomic. This prevents multiple threads from 
        # processing the same job_id simultaneously.
        with self.lock:
            if job_id not in self.jobs:
                return False

            data = self.jobs[job_id]

            # Execute the processor. 
            # Note: The lock is held during processing to guarantee 
            # that no other thread can pick up this job_id while it 
            # is being processed.
            result = processor(data)

            # Store result and remove job atomically
            self.results[job_id] = result
            del self.jobs[job_id]

        return True

    def get_result(self, job_id):
        # Acquire lock before reading shared state
        with self.lock:
            return self.results.get(job_id)