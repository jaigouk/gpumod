import threading


class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        self.lock = threading.Lock()  # Lock protecting jobs and results

    def add_job(self, job_id, data):
        with self.lock:
            self.jobs[job_id] = data
            return job_id

    def process_job(self, job_id, processor):
        # Acquire lock only to check existence and retrieve data atomically
        with self.lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs[job_id]
            # Remove the job from the queue while we still hold the lock
            # so no other thread can pick it up again
            del self.jobs[job_id]

        # Process outside the lock to avoid blocking other threads
        result = processor(data)

        # Acquire lock only for writing the result
        with self.lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        with self.lock:
            return self.results.get(job_id)