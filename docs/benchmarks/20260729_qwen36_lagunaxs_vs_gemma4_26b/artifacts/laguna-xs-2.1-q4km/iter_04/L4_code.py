import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        self.lock = threading.Lock()  # Introduce a lock for synchronization

    def add_job(self, job_id, data):
        with self.lock:  # Acquire the lock to safely add the job
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        with self.lock:  # Acquire the lock to safely retrieve and remove the job
            if job_id not in self.jobs:
                return False
            data = self.jobs[job_id]
            del self.jobs[job_id]  # Remove job after taking ownership

        # Process outside the lock to avoid holding it during potentially lengthy processing
        result = processor(data)

        with self.lock:  # Acquire the lock again to store the result safely
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        with self.lock:  # Acquire the lock to safely access results
            return self.results.get(job_id)