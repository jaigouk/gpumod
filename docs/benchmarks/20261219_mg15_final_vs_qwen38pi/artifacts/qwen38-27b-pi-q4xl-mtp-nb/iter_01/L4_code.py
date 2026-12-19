import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        self.lock = threading.Lock()

    def add_job(self, job_id, data):
        with self.lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # Acquire the lock to ensure atomic check-and-act
        with self.lock:
            if job_id not in self.jobs:
                return False

            data = self.jobs[job_id]

        # Process outside the lock to avoid blocking other threads during processing
        result = processor(data)

        # Re-acquire the lock to update results and remove the job atomically
        with self.lock:
            # Check again in case another thread processed it while we were processing (though less likely, it's safer)
            if job_id not in self.jobs:
                return False

            self.results[job_id] = result
            del self.jobs[job_id]

        return True

    def get_result(self, job_id):
        with self.lock:
            return self.results.get(job_id)