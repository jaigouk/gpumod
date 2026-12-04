import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # Initialize a lock to protect shared state
        self.lock = threading.Lock()

    def add_job(self, job_id, data):
        # Protect write access to self.jobs
        with self.lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # Acquire lock to ensure atomicity of the check, read, process, 
        # write, and delete sequence.
        with self.lock:
            if job_id not in self.jobs:
                return False

            data = self.jobs[job_id]

            # Note: In a high-performance system, you might want to release 
            # the lock before calling processor(data) to allow other threads 
            # to run. However, doing so requires removing the job from 
            # self.jobs immediately (using pop) to prevent duplicate processing.
            # To strictly preserve the original logic flow (where the job 
            # remains in self.jobs until the result is saved), we hold the 
            # lock during processing.
            result = processor(data)

            # These operations must be atomic with respect to other threads
            self.results[job_id] = result
            del self.jobs[job_id]

            return True

    def get_result(self, job_id):
        # Protect read access to self.results for consistency
        with self.lock:
            return self.results.get(job_id)