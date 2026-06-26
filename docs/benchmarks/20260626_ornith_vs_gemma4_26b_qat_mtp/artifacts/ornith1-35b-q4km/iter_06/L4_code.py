import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # 1. Initialize a lock to protect shared state
        self.lock = threading.Lock()

    def add_job(self, job_id, data):
        # 2. Lock during dictionary update
        with self.lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # 3. Lock to atomically check existence and remove the job.
        # This prevents multiple threads from picking up the same job_id.
        with self.lock:
            if job_id not in self.jobs:
                return False

            data = self.jobs[job_id]
            del self.jobs[job_id]  # Remove immediately to claim the job

        # 4. Process outside the lock (best practice) to avoid blocking 
        # other threads from accessing the queue while the processor runs.
        result = processor(data)

        # 5. Lock during result write to prevent simultaneous writes
        with self.lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        # 6. Lock during read to ensure consistency
        with self.lock:
            return self.results.get(job_id)