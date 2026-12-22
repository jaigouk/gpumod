import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # One lock protects both dicts
        self.lock = threading.Lock()

    def add_job(self, job_id, data):
        with self.lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # Atomically check-and-remove the job.
        # Only the thread that successfully pops it will process it.
        with self.lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs.pop(job_id)

        # Process outside the lock to allow concurrency
        # and avoid blocking other threads.
        try:
            result = processor(data)
        except Exception:
            # On failure, optionally put job back or record error.
            # Here we return False without storing a result.
            return False

        with self.lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        with self.lock:
            return self.results.get(job_id)