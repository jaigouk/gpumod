import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # Initialize a lock to protect shared state
        self.lock = threading.Lock()

    def add_job(self, job_id, data):
        # Protect the write to self.jobs
        with self.lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # Acquire the lock to ensure thread-safe access to self.jobs and self.results.
        # We hold the lock during processing to prevent other threads from 
        # accessing or deleting this job_id concurrently (preventing double-processing 
        # or KeyErrors).
        with self.lock:
            if job_id not in self.jobs:
                return False

            data = self.jobs[job_id]

            # Note: In a high-performance scenario, you might want to 'pop' the job 
            # from self.jobs here to release the lock and allow other threads to run.
            # However, doing so would change the logic (job would be lost if processing fails).
            # To strictly preserve the original behavior (job persists until success),
            # we keep the job in the dictionary and hold the lock.
            result = processor(data)

            # These operations are now safe from concurrent access
            self.results[job_id] = result
            del self.jobs[job_id]
            return True

    def get_result(self, job_id):
        # Protect the read from self.results
        with self.lock:
            return self.results.get(job_id)