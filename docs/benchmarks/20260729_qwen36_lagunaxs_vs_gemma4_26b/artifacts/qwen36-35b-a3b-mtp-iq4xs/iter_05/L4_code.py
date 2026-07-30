import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # Initialize a lock to protect shared state
        self.lock = threading.Lock()

    def add_job(self, job_id, data):
        # Lock access to the jobs dictionary
        with self.lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # Lock to atomically check existence, retrieve data, and remove the job
        with self.lock:
            if job_id not in self.jobs:
                return False

            data = self.jobs[job_id]
            # Remove the job from the queue immediately to prevent duplicate processing.
            # This effectively "claims" the job for this thread.
            del self.jobs[job_id]

        # Process the job outside the lock to allow concurrency.
        # Other threads can now pick up different jobs while this one is processing.
        result = processor(data)

        # Lock to safely write the result
        with self.lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        # Lock to safely read the results dictionary
        with self.lock:
            return self.results.get(job_id)