import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        self.lock = threading.Lock()  # Initialize the lock

    def add_job(self, job_id, data):
        with self.lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        with self.lock:
            if job_id not in self.jobs:
                return False
            # Get the data and remove from jobs atomically to prevent double processing
            data = self.jobs.pop(job_id)

        # Perform the processing outside of the lock to allow concurrency for long-running tasks
        result = processor(data)

        with self.lock:
            self.results[job_id] = result  # Store the result atomically

        return True

    def get_result(self, job_id):
        with self.lock:
            return self.results.get(job_id)