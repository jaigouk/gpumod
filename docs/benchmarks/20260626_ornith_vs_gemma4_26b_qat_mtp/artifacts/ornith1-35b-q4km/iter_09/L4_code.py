import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # Create a lock to synchronize access to shared state
        self.lock = threading.Lock()

    def add_job(self, job_id, data):
        # Lock ensures that adding a job is atomic
        with self.lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # Lock ensures that the check, read, write, and delete happen 
        # without interruption from other threads.
        with self.lock:
            if job_id not in self.jobs:
                return False

            data = self.jobs[job_id]
            result = processor(data)

            # The race condition is fixed here because we hold the lock
            self.results[job_id] = result

            del self.jobs[job_id]
        return True

    def get_result(self, job_id):
        # Lock ensures we get a consistent view of the results
        with self.lock:
            return self.results.get(job_id)