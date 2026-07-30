import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        self.lock = threading.Lock()  # Added lock for synchronization

    def add_job(self, job_id, data):
        with self.lock:  # Acquire lock to safely modify jobs dictionary
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        with self.lock:  # Entire block must be atomic to prevent race conditions
            if job_id not in self.jobs:
                return False

            data = self.jobs[job_id]
            try:
                result = processor(data)
                # Safely store result and clean up under lock
                self.results[job_id] = result
                del self.jobs[job_id]  # Remove job from queue only after processing completes
            except Exception as e:
                # Optional error handling: log, re-raise, etc.
                raise
            return True

    def get_result(self, job_id):
        with self.lock:  # Ensure consistent read of results dictionary
            return self.results.get(job_id)