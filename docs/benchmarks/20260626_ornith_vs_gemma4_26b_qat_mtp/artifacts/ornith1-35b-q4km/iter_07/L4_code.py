import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # Create a lock to synchronize access to shared state
        self.lock = threading.Lock()

    def add_job(self, job_id, data):
        # Acquire lock to safely update the jobs dictionary
        with self.lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # Acquire lock to ensure the entire check-process-write-delete 
        # sequence is atomic. This prevents multiple threads from 
        # processing the same job_id simultaneously.
        with self.lock:
            if job_id not in self.jobs:
                return False

            data = self.jobs[job_id]

            # Note: The lock is held during processor execution.
            # This serializes job processing but ensures thread safety 
            # for the shared dictionaries.
            result = processor(data)

            self.results[job_id] = result
            del self.jobs[job_id]
        return True

    def get_result(self, job_id):
        # Acquire lock to safely read from results dictionary
        with self.lock:
            return self.results.get(job_id)