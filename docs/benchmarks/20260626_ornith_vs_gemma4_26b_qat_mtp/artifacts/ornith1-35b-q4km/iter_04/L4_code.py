import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        self.lock = threading.Lock()  # 1. Initialize a lock for synchronization

    def add_job(self, job_id, data):
        # 2. Protect writes to self.jobs
        with self.lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # 3. Protect the check, read, and delete operations on self.jobs
        # We must acquire the lock to ensure we are the only thread 
        # claiming this job.
        with self.lock:
            if job_id not in self.jobs:
                return False

            # We remove the job from the queue immediately to prevent 
            # other threads from picking it up (double processing).
            data = self.jobs.pop(job_id)

        # 4. Process the data outside the lock.
        # This allows other workers to pick up different jobs while 
        # this processor is working.
        result = processor(data)

        # 5. Protect writes to self.results
        with self.lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        # 6. Protect reads of self.results for consistency
        with self.lock:
            return self.results.get(job_id)