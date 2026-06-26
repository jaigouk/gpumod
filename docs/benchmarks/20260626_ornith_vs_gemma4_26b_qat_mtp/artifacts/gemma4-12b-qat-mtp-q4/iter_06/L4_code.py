import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # A lock to synchronize access to the shared dictionaries
        self.lock = threading.Lock()

    def add_job(self, job_id, data):
        with self.lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        data = None

        # Critical Section: Check and "claim" the job
        with self.lock:
            if job_id not in self.jobs:
                return False

            # pop() removes the job from the dict and returns the data
            # This ensures only one thread can ever "own" this job_id
            data = self.jobs.pop(job_id)

        # The processor runs OUTSIDE the lock. 
        # This allows other threads to process other jobs concurrently.
        result = processor(data)

        # Critical Section: Save the result
        with self.lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        with self.lock:
            return self.results.get(job_id)