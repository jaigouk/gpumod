import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # Initialize a lock to synchronize access to shared state
        self.lock = threading.Lock()

    def add_job(self, job_id, data):
        # Acquire lock before modifying the shared jobs dictionary
        with self.lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # Acquire lock to ensure the check, read, process, write, and delete
        # operations happen atomically for this job.
        with self.lock:
            if job_id not in self.jobs:
                return False

            data = self.jobs[job_id]

            # Note: In a high-performance scenario, we might want to release the lock
            # while 'processor(data)' runs. However, doing so safely would require
            # removing the job from self.jobs immediately (using pop) to prevent
            # other threads from grabbing it. 
            # To preserve the original logic flow (deleting after processing) and
            # strictly fix the race condition, we hold the lock during processing.
            result = processor(data)

            self.results[job_id] = result
            del self.jobs[job_id]
            return True

    def get_result(self, job_id):
        # Acquire lock to ensure we read a consistent state
        with self.lock:
            return self.results.get(job_id)