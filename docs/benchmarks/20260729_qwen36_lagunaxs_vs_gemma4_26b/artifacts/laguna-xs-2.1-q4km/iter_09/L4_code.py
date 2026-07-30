import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        self.lock = threading.Lock()  # Lock to protect shared data

    def add_job(self, job_id, data):
        with self.lock:  # Acquire lock before modifying jobs dict
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        with self.lock:  # Acquiring lock to safely access jobs and delete once retrieved
            if job_id not in self.jobs:
                return False

            # Take the job from queue atomically
            data = self.jobs[job_id]
            del self.jobs[job_id]  # Remove before processing to prevent re-acquisition

        # Process outside of lock to allow concurrent operations on other jobs
        try:
            result = processor(data)
        except Exception:
            # Optional: Handle exceptions here as needed (e.g., logging, re-queueing)
            raise

        with self.lock:  # Lock again before updating results
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        with self.lock:  # Acquire lock to safely read results
            return self.results.get(job_id)