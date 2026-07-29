import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        self.lock = threading.Lock()  # Single lock to protect both dictionaries

    def add_job(self, job_id, data):
        with self.lock:
            self.jobs[job_id] = data
            return job_id

    def process_job(self, job_id, processor):
        with self.lock:
            if job_id not in self.jobs:
                return False

            # Move job from pending to processing state (atomically)
            data = self.jobs[job_id]
            del self.jobs[job_id]  # Remove immediately to prevent other threads from processing it

        # Process outside the lock to allow concurrent processing of different jobs
        result = processor(data)

        with self.lock:
            # Store result safely
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        with self.lock:
            return self.results.get(job_id)