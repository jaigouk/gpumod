import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # Initialize a lock to protect shared state
        self.lock = threading.Lock()

    def add_job(self, job_id, data):
        # Protect the shared jobs dictionary from concurrent writes
        with self.lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # Acquire lock to safely check and claim the job
        with self.lock:
            if job_id not in self.jobs:
                return False

            # Atomically remove the job from the queue to prevent 
            # multiple threads from processing the same job.
            # We remove it here (before processing) so we can release 
            # the lock and allow concurrency during the processor execution.
            data = self.jobs.pop(job_id)

        # Process the job outside the lock to avoid blocking other threads
        result = processor(data)

        # Acquire lock again to safely store the result
        with self.lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        # Protect read access to the shared results dictionary
        with self.lock:
            return self.results.get(job_id)