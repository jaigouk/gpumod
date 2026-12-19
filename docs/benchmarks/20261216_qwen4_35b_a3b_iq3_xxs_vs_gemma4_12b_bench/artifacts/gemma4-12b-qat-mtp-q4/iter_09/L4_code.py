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

        # Use the lock only to safely retrieve and remove the job
        with self.lock:
            if job_id not in self.jobs:
                return False

            # We "pop" the job so that no other thread can 
            # attempt to process it simultaneously.
            data = self.jobs.pop(job_id)

        # The processor is called OUTSIDE the lock.
        # This allows multiple threads to run different processors
        # in parallel without blocking each other.
        result = processor(data)

        with self.lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        with self.lock:
            return self.results.get(job_id)