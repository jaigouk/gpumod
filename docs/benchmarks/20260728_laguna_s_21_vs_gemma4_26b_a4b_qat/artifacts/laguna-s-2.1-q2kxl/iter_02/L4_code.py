import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        self.lock = threading.Lock()

    def add_job(self, job_id, data):
        with self.lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        with self.lock:
            # Check if job exists and hasn't been processed yet
            if job_id not in self.jobs:
                return False

            # Remove the job from queue to claim it (atomic operation)
            data = self.jobs.pop(job_id)

        # Process the job outside of lock to avoid holding lock during execution
        # This allows other operations to proceed while this job runs
        result = processor(data)

        # Store the result with proper synchronization
        with self.lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        with self.lock:
            return self.results.get(job_id)